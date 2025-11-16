
import React, { useState, useRef, useCallback, useEffect } from 'react';
import { GoogleGenAI, LiveServerMessage, Modality, Blob, Type } from '@google/genai';
import { SessionStatus, TranscriptEntry } from './types';
import { decode, decodeAudioData, createBlob, concatenateAudioBuffers } from './lib/audioUtils';

// Constants
const INPUT_SAMPLE_RATE = 16000;
const OUTPUT_SAMPLE_RATE = 24000;
const SCRIPT_PROCESSOR_BUFFER_SIZE = 4096;

// A local interface for the session object, as it is not exported from the library.
interface LiveSession {
  close(): void;
  sendRealtimeInput(request: { media: Blob }): void;
}

// FIX: Resolve TypeScript error by moving the `AIStudio` interface definition into the `declare global` block. This ensures that the interface is declared in the global scope, preventing type conflicts when augmenting the global `Window` object.
// A local interface for aistudio window object
declare global {
    interface AIStudio {
        hasSelectedApiKey: () => Promise<boolean>;
        // FIX: Changed return type from `Promise<boolean>` to `Promise<void>` to match the expected type from a different declaration and resolve the TypeScript error.
        openSelectKey: () => Promise<void>;
    }
    interface Window {
        aistudio?: AIStudio;
    }
}


const StatusIndicator: React.FC<{ status: SessionStatus }> = ({ status }) => {
    const getStatusInfo = () => {
        switch (status) {
            case SessionStatus.IDLE:
                return { text: 'Idle', color: 'bg-gray-500' };
            case SessionStatus.CONNECTING:
                return { text: 'Connecting...', color: 'bg-yellow-500 animate-pulse' };
            case SessionStatus.LISTENING:
                return { text: 'Listening...', color: 'bg-green-500 animate-pulse' };
            case SessionStatus.PROCESSING:
                return { text: 'Processing...', color: 'bg-blue-500 animate-pulse' };
            case SessionStatus.SPEAKING:
                return { text: 'Speaking...', color: 'bg-purple-500' };
            case SessionStatus.ERROR:
                return { text: 'Error', color: 'bg-red-500' };
            default:
                return { text: 'Unknown', color: 'bg-gray-700' };
        }
    };
    const { text, color } = getStatusInfo();
    return (
        <div className="flex items-center space-x-2">
            <div className={`w-3 h-3 rounded-full ${color}`}></div>
            <span className="text-sm text-gray-300">{text}</span>
        </div>
    );
};


const App: React.FC = () => {
    const [sessionStatus, setSessionStatus] = useState<SessionStatus>(SessionStatus.IDLE);
    const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
    const [errorMessage, setErrorMessage] = useState<string | null>(null);
    const [isKeySelected, setIsKeySelected] = useState<boolean>(false);

    const sessionPromiseRef = useRef<Promise<LiveSession> | null>(null);
    const inputAudioContextRef = useRef<AudioContext | null>(null);
    const outputAudioContextRef = useRef<AudioContext | null>(null);
    const mediaStreamRef = useRef<MediaStream | null>(null);
    const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);
    const audioSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
    const nextStartTimeRef = useRef<number>(0);
    const keepAliveIntervalRef = useRef<number | null>(null);
    const sessionKeepAliveIntervalRef = useRef<number | null>(null);
    const currentModelAudioChunksRef = useRef<AudioBuffer[]>([]);
    
    const transcriptEndRef = useRef<HTMLDivElement | null>(null);

    useEffect(() => {
        transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [transcript]);

    // Check for API key on initial load
    useEffect(() => {
        const checkApiKey = async () => {
            if (await window.aistudio?.hasSelectedApiKey()) {
                setIsKeySelected(true);
            }
        };
        checkApiKey();
    }, []);

    const stopConversation = useCallback(async () => {
        setSessionStatus(SessionStatus.IDLE);

        if (keepAliveIntervalRef.current) {
            clearInterval(keepAliveIntervalRef.current);
            keepAliveIntervalRef.current = null;
        }

        if (sessionKeepAliveIntervalRef.current) {
            clearInterval(sessionKeepAliveIntervalRef.current);
            sessionKeepAliveIntervalRef.current = null;
        }
        
        if (sessionPromiseRef.current) {
            try {
                const session = await sessionPromiseRef.current;
                session.close();
            } catch (error) {
                console.error("Error closing session:", error);
            }
            sessionPromiseRef.current = null;
        }

        if (scriptProcessorRef.current) {
            scriptProcessorRef.current.disconnect();
            scriptProcessorRef.current = null;
        }
        
        mediaStreamRef.current?.getTracks().forEach(track => track.stop());
        mediaStreamRef.current = null;

        inputAudioContextRef.current?.close().catch(console.error);
        inputAudioContextRef.current = null;
        
        outputAudioContextRef.current?.close().catch(console.error);
        outputAudioContextRef.current = null;

        audioSourcesRef.current.forEach(source => source.stop());
        audioSourcesRef.current.clear();
        nextStartTimeRef.current = 0;
        currentModelAudioChunksRef.current = [];

    }, []);

    const postProcessModelTurn = useCallback(async (entryIndex: number, textToProcess: string) => {
        if (textToProcess.trim().length < 2) {
            return;
        }

        const isJapanese = /[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FAF]/.test(textToProcess);
        const isPotentiallyNonEnglish = /[^\x00-\x7F]/.test(textToProcess);

        try {
            const apiKey = process.env.API_KEY;
            if (!apiKey) return;
            const ai = new GoogleGenAI({ apiKey });

            if (isJapanese) {
                const response = await ai.models.generateContent({
                    model: 'gemini-2.5-flash',
                    contents: `For the following Japanese text, provide its Romaji transliteration and English translation. Text: "${textToProcess}"`,
                    config: {
                        responseMimeType: "application/json",
                        responseSchema: {
                            type: Type.OBJECT,
                            properties: {
                                romaji: {
                                    type: Type.STRING,
                                    description: "The Romaji (romanized) version of the Japanese text."
                                },
                                translation: {
                                    type: Type.STRING,
                                    description: "The English translation of the Japanese text."
                                }
                            },
                            required: ["romaji", "translation"]
                        },
                    },
                });
                
                try {
                    const result = JSON.parse(response.text);
                    const { romaji, translation } = result;

                    setTranscript(prev => {
                        const newTranscript = [...prev];
                        if (newTranscript[entryIndex]) {
                            newTranscript[entryIndex].romaji = romaji;
                            newTranscript[entryIndex].translation = translation;
                        }
                        return newTranscript;
                    });
                } catch (e) {
                    console.error("Failed to parse JSON from model response:", e, response.text);
                }

            } else if (isPotentiallyNonEnglish) {
                const response = await ai.models.generateContent({
                    model: 'gemini-2.5-flash',
                    contents: `Translate the following text to English. Provide only the translation, without any additional comments or explanations: "${textToProcess}"`,
                });
                const translation = response.text.trim();

                setTranscript(prev => {
                    const newTranscript = [...prev];
                    if (newTranscript[entryIndex]) {
                        newTranscript[entryIndex].translation = translation;
                    }
                    return newTranscript;
                });
            }
        } catch (error) {
            console.error("Failed to post-process model text:", error);
        }
    }, []);

    const handleOnMessage = useCallback(async (message: LiveServerMessage) => {
        if (message.serverContent?.outputTranscription) {
            const text = message.serverContent.outputTranscription.text;
            setTranscript(prev => {
                const last = prev[prev.length - 1];
                if (last && last.speaker === 'model' && !last.isFinal) {
                    last.text += text;
                    return [...prev.slice(0, -1), last];
                }
                currentModelAudioChunksRef.current = []; // Start collecting audio for new model turn
                return [...prev, { speaker: 'model', text, isFinal: false }];
            });
            setSessionStatus(SessionStatus.SPEAKING);
        } else if (message.serverContent?.inputTranscription) {
            const text = message.serverContent.inputTranscription.text;
            setTranscript(prev => {
                const last = prev[prev.length - 1];
                if (last && last.speaker === 'user' && !last.isFinal) {
                    last.text += text;
                    return [...prev.slice(0, -1), last];
                }
                return [...prev, { speaker: 'user', text, isFinal: false }];
            });
        }
        
        if (message.serverContent?.turnComplete) {
            setSessionStatus(SessionStatus.LISTENING);
            setTranscript(prev => {
                if (prev.length === 0) return prev;
                
                const newTranscript = [...prev];
                const lastEntryIndex = newTranscript.length - 1;
                const lastEntry = newTranscript[lastEntryIndex];

                if (!lastEntry.isFinal) {
                    const finalEntry = { ...lastEntry, isFinal: true };
                    newTranscript[lastEntryIndex] = finalEntry;
    
                    if (finalEntry.speaker === 'model') {
                        postProcessModelTurn(lastEntryIndex, finalEntry.text);
                        if (outputAudioContextRef.current && currentModelAudioChunksRef.current.length > 0) {
                            const fullAudio = concatenateAudioBuffers(currentModelAudioChunksRef.current, outputAudioContextRef.current);
                            finalEntry.audioBuffer = fullAudio;
                            currentModelAudioChunksRef.current = []; // Reset for next turn
                        }
                    }
                    return newTranscript;
                }
                return prev;
            });
        }

        const base64Audio = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
        if (base64Audio && outputAudioContextRef.current) {
            const audioContext = outputAudioContextRef.current;
            nextStartTimeRef.current = Math.max(nextStartTimeRef.current, audioContext.currentTime);
            
            const audioBuffer = await decodeAudioData(decode(base64Audio), audioContext, OUTPUT_SAMPLE_RATE, 1);
            currentModelAudioChunksRef.current.push(audioBuffer);
            
            const source = audioContext.createBufferSource();
            source.buffer = audioBuffer;
            source.connect(audioContext.destination);
            
            source.addEventListener('ended', () => {
                audioSourcesRef.current.delete(source);
            });
            
            source.start(nextStartTimeRef.current);
            nextStartTimeRef.current += audioBuffer.duration;
            audioSourcesRef.current.add(source);
        }
        
        const interrupted = message.serverContent?.interrupted;
        if (interrupted) {
            audioSourcesRef.current.forEach(source => source.stop());
            audioSourcesRef.current.clear();
            nextStartTimeRef.current = 0;
            console.log("Model output was interrupted.");
        }

    }, [postProcessModelTurn]);

    const startConversation = useCallback(async () => {
        if (!isKeySelected) {
            setErrorMessage("Please select an API key before starting.");
            setSessionStatus(SessionStatus.ERROR);
            return;
        }

        setErrorMessage(null);
        setTranscript([]);
        setSessionStatus(SessionStatus.CONNECTING);

        const apiKey = process.env.API_KEY;
        if (!apiKey) {
            setErrorMessage("API key not found. Please select a valid API key.");
            setSessionStatus(SessionStatus.ERROR);
            setIsKeySelected(false);
            return;
        }

        try {
            const ai = new GoogleGenAI({ apiKey });
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaStreamRef.current = stream;

            inputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: INPUT_SAMPLE_RATE });
            outputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: OUTPUT_SAMPLE_RATE });

            if (keepAliveIntervalRef.current) {
                clearInterval(keepAliveIntervalRef.current);
            }
            keepAliveIntervalRef.current = window.setInterval(() => {
                if (inputAudioContextRef.current?.state === 'suspended') {
                    console.log('Input audio context suspended, resuming...');
                    inputAudioContextRef.current.resume();
                }
                if (outputAudioContextRef.current?.state === 'suspended') {
                    console.log('Output audio context suspended, resuming...');
                    outputAudioContextRef.current.resume();
                }
            }, 3000);

            sessionPromiseRef.current = ai.live.connect({
                model: 'gemini-2.5-flash-native-audio-preview-09-2025',
                callbacks: {
                    onopen: () => {
                        setSessionStatus(SessionStatus.LISTENING);
                        const inputSource = inputAudioContextRef.current!.createMediaStreamSource(stream);
                        scriptProcessorRef.current = inputAudioContextRef.current!.createScriptProcessor(SCRIPT_PROCESSOR_BUFFER_SIZE, 1, 1);
                        
                        scriptProcessorRef.current.onaudioprocess = (audioProcessingEvent) => {
                            const inputData = audioProcessingEvent.inputBuffer.getChannelData(0);
                            const pcmBlob = createBlob(inputData);
                            sessionPromiseRef.current?.then((session) => {
                                session.sendRealtimeInput({ media: pcmBlob });
                            });
                        };
                        
                        inputSource.connect(scriptProcessorRef.current);
                        scriptProcessorRef.current.connect(inputAudioContextRef.current!.destination);

                        // Start session keep-alive to prevent disconnection
                        if (sessionKeepAliveIntervalRef.current) {
                            clearInterval(sessionKeepAliveIntervalRef.current);
                        }
                        sessionKeepAliveIntervalRef.current = window.setInterval(() => {
                            // Create a small silent audio blob to send as a ping
                            const silentAudio = new Float32Array(128).fill(0);
                            const silentBlob = createBlob(silentAudio);
                            sessionPromiseRef.current?.then((session) => {
                                console.log('Sending session keep-alive ping.');
                                session.sendRealtimeInput({ media: silentBlob });
                            });
                        }, 50000); // Send a ping every 50 seconds
                    },
                    onmessage: handleOnMessage,
                    onerror: (e: ErrorEvent) => {
                        console.error("Session error:", e);
                        let message = 'An unknown error occurred during the session.';
                        if (e.message) {
                            const lowerCaseMessage = e.message.toLowerCase();
                            if (lowerCaseMessage.includes('network error') || lowerCaseMessage.includes('requested entity was not found')) {
                                message = 'Connection lost. This might be due to an invalid API key or network issue. Please select your key again.';
                                setIsKeySelected(false); // Reset to allow re-selection of key
                            } else if (lowerCaseMessage.includes('internal error')) {
                                message = 'An internal server error occurred. This may be a temporary issue. Please try again.';
                            } else {
                                message = e.message;
                            }
                        }
                        setErrorMessage(message);
                        setSessionStatus(SessionStatus.ERROR);
                        stopConversation();
                    },
                    onclose: () => {
                        console.log("Session closed.");
                        stopConversation();
                    },
                },
                config: {
                    responseModalities: [Modality.AUDIO],
                    inputAudioTranscription: {},
                    outputAudioTranscription: {},
                    speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Zephyr' } } },
                    systemInstruction: 'You are Gemini, a friendly and helpful multilingual AI assistant. Your goal is to have a natural, long-running conversation. Always respond in the same language the user is speaking. Keep your responses concise. If the user pauses for a few moments, feel free to ask a question to keep the conversation going.',
                },
            });

            await sessionPromiseRef.current;
        } catch (error) {
            console.error("Failed to start conversation:", error);
            let message = "An unknown error occurred while starting.";
            if (error instanceof Error && error.message) {
                const lowerCaseMessage = error.message.toLowerCase();
                if (lowerCaseMessage.includes('network error') || lowerCaseMessage.includes('requested entity was not found')) {
                    message = 'Connection failed. This is often due to an invalid API key. Please select your key again.';
                    setIsKeySelected(false); // Reset to allow re-selection of key
                } else {
                    message = error.message;
                }
            }
            setErrorMessage(message);
            setSessionStatus(SessionStatus.ERROR);
            await stopConversation();
        }
    }, [isKeySelected, handleOnMessage, stopConversation]);

    const handleSelectKey = async () => {
        // Assume success to avoid race conditions
        await window.aistudio?.openSelectKey();
        setIsKeySelected(true);
        setErrorMessage(null); // Clear previous errors
    };
    
    // Cleanup on unmount
    useEffect(() => {
        return () => {
            stopConversation();
        };
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const playAudio = useCallback(async (audioBuffer: AudioBuffer) => {
        if (!outputAudioContextRef.current || !audioBuffer) {
            console.error("Playback failed: no audio context or buffer.");
            return;
        }
        const audioContext = outputAudioContextRef.current;
    
        if (audioContext.state === 'closed') {
            console.error("Playback failed: AudioContext is closed.");
            setErrorMessage("Cannot play audio. Please start a new conversation.");
            return;
        }
    
        if (audioContext.state === 'suspended') {
            try {
                await audioContext.resume();
            } catch (e) {
                console.error("Error resuming AudioContext:", e);
                setErrorMessage("Could not activate audio. Please click again.");
                return;
            }
        }
        
        // After attempting to resume, check state again.
        if (audioContext.state !== 'running') {
            console.error(`Playback failed: AudioContext state is '${audioContext.state}', not 'running'.`);
            setErrorMessage("Audio system could not be started. You may need to interact with the page first.");
            return;
        }
    
        try {
            const source = audioContext.createBufferSource();
            source.buffer = audioBuffer;
            source.connect(audioContext.destination);
            source.start(0);
        } catch (e) {
            console.error("Error playing audio source:", e);
            setErrorMessage("An error occurred during audio playback.");
        }
    }, []);

    const isConversationActive = sessionStatus !== SessionStatus.IDLE && sessionStatus !== SessionStatus.ERROR;

    const renderTranscriptEntry = (entry: TranscriptEntry) => {
        const textClasses = `text-white whitespace-pre-wrap ${!entry.isFinal ? 'opacity-70' : ''}`;
        const hasExtraInfo = entry.romaji || entry.translation;
    
        return (
            <div className="flex items-start gap-2">
                <div className="flex-grow">
                    <p className={textClasses}>{entry.text}</p>
                    {hasExtraInfo && <div className="mt-2 pt-2 border-t border-gray-600/50">
                        {entry.romaji && (
                             <p className="text-indigo-300 italic text-sm">
                                {entry.romaji}
                            </p>
                        )}
                        {entry.translation && (
                            <p className={`text-gray-400 italic text-sm ${entry.romaji ? 'mt-1' : ''}`}>
                                {entry.translation}
                            </p>
                        )}
                    </div>}
                </div>
                {entry.speaker === 'model' && entry.isFinal && entry.audioBuffer && (
                    <button
                        onClick={() => playAudio(entry.audioBuffer!)}
                        className="p-1 rounded-full text-gray-300 hover:bg-gray-600 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-gray-700 focus:ring-white flex-shrink-0 self-center"
                        aria-label="Play audio"
                    >
                        <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" viewBox="0 0 20 20" fill="currentColor">
                            <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM9.555 7.168A1 1 0 008 8v4a1 1 0 001.555.832l3-2a1 1 0 000-1.664l-3-2z" clipRule="evenodd" />
                        </svg>
                    </button>
                )}
            </div>
        );
    }


    return (
        <div className="bg-gray-900 text-white min-h-screen flex flex-col font-sans">
            <header className="bg-gray-800 shadow-md p-4 flex justify-between items-center">
                <h1 className="text-xl font-bold text-gray-100">Gemini Real-Time Voice Chat</h1>
                <StatusIndicator status={sessionStatus} />
            </header>

            <main className="flex-grow flex flex-col p-4 md:p-6 overflow-hidden">
                <div className="bg-gray-800 rounded-lg shadow-inner flex-grow overflow-y-auto p-4 space-y-4">
                    {transcript.length === 0 && (
                        <div className="flex items-center justify-center h-full">
                            <p className="text-gray-400">
                                {sessionStatus === SessionStatus.IDLE || sessionStatus === SessionStatus.ERROR
                                ? 'Click the button below to begin.'
                                : 'Start speaking...'}
                            </p>
                        </div>
                    )}
                    {transcript.map((entry, index) => (
                        <div key={index} className={`flex items-start gap-3 ${entry.speaker === 'user' ? 'justify-end' : ''}`}>
                            {entry.speaker === 'model' && (
                                <div className="w-8 h-8 rounded-full bg-indigo-500 flex items-center justify-center flex-shrink-0">
                                    <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5 text-white" viewBox="0 0 20 20" fill="currentColor"><path fillRule="evenodd" d="M10 9a3 3 0 100-6 3 3 0 000 6zm-7 9a7 7 0 1114 0H3z" clipRule="evenodd" /></svg>
                                </div>
                            )}
                            <div className={`max-w-xs md:max-w-md lg:max-w-2xl px-4 py-2 rounded-lg ${entry.speaker === 'user' ? 'bg-blue-600' : 'bg-gray-700'}`}>
                                {renderTranscriptEntry(entry)}
                            </div>
                            {entry.speaker === 'user' && (
                                <div className="w-8 h-8 rounded-full bg-gray-600 flex items-center justify-center flex-shrink-0">
                                    <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5 text-white" viewBox="0 0 20 20" fill="currentColor"><path d="M3 17a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zM6.293 6.707a1 1 0 010-1.414l3-3a1 1 0 011.414 0l3 3a1 1 0 01-1.414 1.414L11 5.414V13a1 1 0 11-2 0V5.414L7.707 6.707a1 1 0 01-1.414 0z" /></svg>
                                </div>
                            )}
                        </div>
                    ))}
                    <div ref={transcriptEndRef} />
                </div>
            </main>

            <footer className="bg-gray-800 p-4 border-t border-gray-700 flex flex-col items-center justify-center">
                 {errorMessage && <p className="text-red-400 mb-4 text-center">{errorMessage}</p>}
                
                {!isKeySelected ? (
                    <div className="text-center">
                        <button
                            onClick={handleSelectKey}
                            className="bg-blue-600 hover:bg-blue-700 text-white font-bold py-3 px-6 rounded-full transition-colors duration-200 flex items-center space-x-2 shadow-lg"
                        >
                            <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" viewBox="0 0 20 20" fill="currentColor"><path fillRule="evenodd" d="M18 8a6 6 0 01-7.743 5.743L10 14l-1 1-1 1H6v2H2v-4l4.257-4.257A6 6 0 1118 8zm-6-4a4 4 0 100 8 4 4 0 000-8z" clipRule="evenodd" /></svg>
                            <span>Select API Key</span>
                        </button>
                        <p className="text-xs text-gray-400 mt-2">
                            An API key is required. Please read the <a href="https://ai.google.dev/gemini-api/docs/billing" target="_blank" rel="noopener noreferrer" className="underline hover:text-gray-300">billing documentation</a> for more information.
                        </p>
                    </div>
                ) : !isConversationActive ? (
                    <button
                        onClick={startConversation}
                        className="bg-green-600 hover:bg-green-700 text-white font-bold py-3 px-6 rounded-full transition-colors duration-200 flex items-center space-x-2 shadow-lg"
                    >
                        <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" /></svg>
                        <span>Start Conversation</span>
                    </button>
                ) : (
                    <button
                        onClick={stopConversation}
                        className="bg-red-600 hover:bg-red-700 text-white font-bold py-3 px-6 rounded-full transition-colors duration-200 flex items-center space-x-2 shadow-lg"
                    >
                       <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" viewBox="0 0 20 20" fill="currentColor"><path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8 7a1 1 0 00-1 1v4a1 1 0 102 0V8a1 1 0 00-1-1zm4 0a1 1 0 00-1 1v4a1 1 0 102 0V8a1 1 0 00-1-1z" clipRule="evenodd" /></svg>
                        <span>Stop Conversation</span>
                    </button>
                )}
            </footer>
        </div>
    );
};

export default App;
