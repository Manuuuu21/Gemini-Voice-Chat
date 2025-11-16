import { GoogleGenAI, Modality, Type } from '@google/genai';
import { SessionStatus } from './types.js';
import { decode, decodeAudioData, createBlob, concatenateAudioBuffers } from './lib/audioUtils.js';

// Constants
const INPUT_SAMPLE_RATE = 16000;
const OUTPUT_SAMPLE_RATE = 24000;
const SCRIPT_PROCESSOR_BUFFER_SIZE = 4096;

// State
let sessionStatus = SessionStatus.IDLE;
let transcript = [];
let isKeySelected = false;

// DOM Elements
const statusChip = document.getElementById('status-chip');
const statusChipDot = document.getElementById('status-chip-dot');
const statusChipText = document.getElementById('status-chip-text');
const transcriptContainer = document.getElementById('transcript-container');
const transcriptPlaceholder = document.getElementById('transcript-placeholder');
const errorMessageEl = document.getElementById('error-message');
const controlsContainer = document.getElementById('controls-container');
const mainContent = document.querySelector('.main-content');

// Refs for API objects
let sessionPromise = null;
let inputAudioContext = null;
let outputAudioContext = null;
let mediaStream = null;
let scriptProcessor = null;
const audioSources = new Set();
let nextStartTime = 0;
let keepAliveInterval = null;
let sessionKeepAliveInterval = null;
let currentModelAudioChunks = [];

// --- UI Update Functions ---

function updateStatus(newStatus) {
  sessionStatus = newStatus;
  const statusInfo = {
    [SessionStatus.IDLE]: { text: 'Idle', color: 'var(--status-color-idle)', pulse: false },
    [SessionStatus.CONNECTING]: { text: 'Connecting...', color: 'var(--status-color-connecting)', pulse: true },
    [SessionStatus.LISTENING]: { text: 'Listening...', color: 'var(--status-color-listening)', pulse: true },
    [SessionStatus.PROCESSING]: { text: 'Processing...', color: 'var(--status-color-speaking)', pulse: true },
    [SessionStatus.SPEAKING]: { text: 'Speaking...', color: 'var(--status-color-speaking)', pulse: false },
    [SessionStatus.ERROR]: { text: 'Error', color: 'var(--status-color-error)', pulse: false },
  }[newStatus] || { text: 'Unknown', color: 'var(--status-color-idle)', pulse: false };

  statusChipText.textContent = statusInfo.text;
  statusChipDot.style.backgroundColor = statusInfo.color;
  
  statusInfo.pulse 
    ? statusChip.classList.add('animate-pulse') 
    : statusChip.classList.remove('animate-pulse');

  updateFooter();
  updateTranscriptPlaceholder();
}

async function playAudio(audioBuffer) {
    if (!outputAudioContext || !audioBuffer) {
        console.error("Playback failed: no audio context or buffer.");
        return;
    }

    if (outputAudioContext.state === 'closed') {
        console.error("Playback failed: AudioContext is closed.");
        setErrorMessage("Cannot play audio. Please start a new conversation.");
        return;
    }

    if (outputAudioContext.state === 'suspended') {
        try {
            await outputAudioContext.resume();
        } catch (e) {
            console.error("Error resuming AudioContext:", e);
            setErrorMessage("Could not activate audio. Please click again.");
            return;
        }
    }
    
    if (outputAudioContext.state !== 'running') {
        console.error(`Playback failed: AudioContext state is '${outputAudioContext.state}', not 'running'.`);
        setErrorMessage("Audio system could not be started. You may need to interact with the page first.");
        return;
    }

    try {
        const source = outputAudioContext.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(outputAudioContext.destination);
        source.start(0);
    } catch (e) {
        console.error("Error playing audio source:", e);
        setErrorMessage("An error occurred during audio playback.");
    }
}

function renderTranscript() {
    // Determine if the user is scrolled to the bottom before we add new content
    const shouldScroll = mainContent.scrollHeight - mainContent.clientHeight <= mainContent.scrollTop + 5; // 5px tolerance

    transcriptContainer.innerHTML = ''; // Clear previous entries
    if (transcript.length === 0) {
        transcriptContainer.appendChild(transcriptPlaceholder);
        updateTranscriptPlaceholder();
        return;
    }
    
    transcript.forEach(entry => {
        const entryWrapper = document.createElement('div');
        entryWrapper.className = `chat-entry ${entry.speaker}`;
        
        const avatar = document.createElement('div');
        avatar.className = "avatar";
        if (entry.speaker === 'model') {
            avatar.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/></svg>`;
        } else {
            avatar.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm-1-9c0-1.1.9-2 2-2s2 .9 2 2v6c0 1.1-.9 2-2 2s-2-.9-2-2V5zm6 6c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-2.08c3.39-.49 6-3.39 6-6.92h-2z"/></svg>`;
        }
        entryWrapper.appendChild(avatar);

        const bubbleContainer = document.createElement('div');
        bubbleContainer.className = 'chat-bubble-container';

        const bubble = document.createElement('div');
        bubble.className = 'chat-bubble';

        const textContent = document.createElement('div');
        textContent.className = 'text-content';
        if (!entry.isFinal) {
            textContent.classList.add('interim');
        }
        textContent.innerHTML = `<p>${entry.text}</p>`;

        if (entry.romaji || entry.translation) {
            const metadata = document.createElement('div');
            metadata.className = 'metadata';
            if (entry.romaji) {
                metadata.innerHTML += `<p class="romaji">${entry.romaji}</p>`;
            }
            if (entry.translation) {
                metadata.innerHTML += `<p class="translation">${entry.translation}</p>`;
            }
            textContent.appendChild(metadata);
        }
        
        bubble.appendChild(textContent);
        bubbleContainer.appendChild(bubble);

        if (entry.speaker === 'model' && entry.isFinal && entry.audioBuffer) {
            const playButton = document.createElement('button');
            playButton.className = 'replay-button';
            playButton.setAttribute('aria-label', 'Play audio');
            playButton.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>`;
            playButton.onclick = () => playAudio(entry.audioBuffer);
            bubbleContainer.appendChild(playButton);
        }
        
        entryWrapper.appendChild(bubbleContainer);
        transcriptContainer.appendChild(entryWrapper);
    });
    
    // If the user was at the bottom, scroll to the new bottom
    if (shouldScroll) {
        mainContent.scrollTop = mainContent.scrollHeight;
    }
}

function updateTranscriptPlaceholder() {
    if (transcript.length > 0) {
       transcriptPlaceholder.classList.add('hidden');
       return;
    }
    transcriptPlaceholder.classList.remove('hidden');
    const placeholderText = transcriptPlaceholder.querySelector('p');
    if (sessionStatus === SessionStatus.IDLE || sessionStatus === SessionStatus.ERROR) {
        placeholderText.textContent = 'Click the button below to begin.';
    } else {
        placeholderText.textContent = 'Start speaking...';
    }
}

function setErrorMessage(message) {
  if (message) {
    errorMessageEl.textContent = message;
    errorMessageEl.classList.remove('hidden');
  } else {
    errorMessageEl.classList.add('hidden');
  }
}

function updateFooter() {
    controlsContainer.innerHTML = '';
    const isConversationActive = sessionStatus !== SessionStatus.IDLE && sessionStatus !== SessionStatus.ERROR;

    if (!isKeySelected) {
        const selectKeyContainer = document.createElement('div');
        
        const selectKeyButton = document.createElement('button');
        selectKeyButton.className = 'md-button tonal-button';
        selectKeyButton.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M12.65 10A2.5 2.5 0 0 0 10.5 12.15c.66 1.18 2.1 1.63 3.3 1.16.4-.16.72-.49.88-.88A2.5 2.5 0 0 0 12.65 10zM21 10h-3V8h-2v2h-2v2h2v2h2v-2h3v-2zM10 4c-4.42 0-8 3.58-8 8s3.58 8 8 8 8-3.58 8-8c0-1.45-.39-2.8-1.06-4.01l-1.42 1.42C15.83 10.36 16 11.15 16 12c0 3.31-2.69 6-6 6s-6-2.69-6-6 2.69-6 6-6c.85 0 1.64.17 2.37.49l1.42-1.42C12.8 4.39 11.45 4 10 4z"/></svg><span>Select API Key</span>`;
        selectKeyButton.onclick = handleSelectKey;
        
        const billingInfo = document.createElement('p');
        billingInfo.className = 'billing-info';
        billingInfo.innerHTML = `An API key is required. Read the <a href="https://ai.google.dev/gemini-api/docs/billing" target="_blank" rel="noopener noreferrer">billing documentation</a> for info.`;

        selectKeyContainer.appendChild(selectKeyButton);
        selectKeyContainer.appendChild(billingInfo);
        controlsContainer.appendChild(selectKeyContainer);

    } else {
        const fab = document.createElement('button');
        fab.className = 'fab';
        if (!isConversationActive) {
            fab.setAttribute('aria-label', 'Start Conversation');
            fab.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm-1-9c0-1.1.9-2 2-2s2 .9 2 2v6c0 1.1-.9 2-2 2s-2-.9-2-2V5zm6 6c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-2.08c3.39-.49 6-3.39 6-6.92h-2z"/></svg>`;
            fab.onclick = startConversation;
        } else {
            fab.classList.add('stop');
            fab.setAttribute('aria-label', 'Stop Conversation');
            fab.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M6 6h12v12H6z"/></svg>`;
            fab.onclick = () => {
              stopConversation();
              updateStatus(SessionStatus.IDLE);
            };
        }
        controlsContainer.appendChild(fab);
    }
}


// --- Core Application Logic ---

async function stopConversation() {
    if (keepAliveInterval) {
        clearInterval(keepAliveInterval);
        keepAliveInterval = null;
    }
    
    if (sessionKeepAliveInterval) {
        clearInterval(sessionKeepAliveInterval);
        sessionKeepAliveInterval = null;
    }

    if (sessionPromise) {
        try {
            const session = await sessionPromise;
            session.close();
        } catch (error) {
            console.error("Error closing session:", error);
        }
        sessionPromise = null;
    }

    if (scriptProcessor) {
        scriptProcessor.disconnect();
        scriptProcessor = null;
    }
    
    mediaStream?.getTracks().forEach(track => track.stop());
    mediaStream = null;

    inputAudioContext?.close().catch(console.error);
    inputAudioContext = null;
    
    outputAudioContext?.close().catch(console.error);
    outputAudioContext = null;

    audioSources.forEach(source => source.stop());
    audioSources.clear();
    nextStartTime = 0;
    currentModelAudioChunks = [];
}

async function postProcessModelTurn(entryIndex, textToProcess) {
    if (textToProcess.trim().length < 2) return;

    const isJapanese = /[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FAF]/.test(textToProcess);
    const isPotentiallyNonEnglish = /[^\x00-\x7F]/.test(textToProcess);

    try {
        const apiKey = process.env.API_KEY;
        if (!apiKey) return;
        const ai = new GoogleGenAI({ apiKey });

        if (isJapanese) {
            const response = await ai.models.generateContent({
                model: 'gemini-flash-lite-latest',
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
            
            const result = JSON.parse(response.text);
            transcript[entryIndex].romaji = result.romaji;
            transcript[entryIndex].translation = result.translation;

        } else if (isPotentiallyNonEnglish) {
            const response = await ai.models.generateContent({
                model: 'gemini-flash-lite-latest',
                contents: `Translate the following text to English. Provide only the translation: "${textToProcess}"`,
            });
            transcript[entryIndex].translation = response.text.trim();
        }
        renderTranscript();
    } catch (error) {
        console.error("Failed to post-process model text:", error);
    }
}

async function handleOnMessage(message) {
    if (message.serverContent?.outputTranscription) {
        const text = message.serverContent.outputTranscription.text;
        const last = transcript[transcript.length - 1];
        if (last && last.speaker === 'model' && !last.isFinal) {
            last.text += text;
        } else {
            currentModelAudioChunks = []; // Start collecting audio for new model turn
            transcript.push({ speaker: 'model', text, isFinal: false });
        }
        updateStatus(SessionStatus.SPEAKING);
    } else if (message.serverContent?.inputTranscription) {
        const text = message.serverContent.inputTranscription.text;
        const last = transcript[transcript.length - 1];
        if (last && last.speaker === 'user' && !last.isFinal) {
            last.text += text;
        } else {
            transcript.push({ speaker: 'user', text, isFinal: false });
        }
    }
    
    if (message.serverContent?.turnComplete) {
        updateStatus(SessionStatus.LISTENING);
        if (transcript.length > 0) {
            const lastEntryIndex = transcript.length - 1;
            const lastEntry = transcript[lastEntryIndex];
            if (!lastEntry.isFinal) {
                lastEntry.isFinal = true;
                if (lastEntry.speaker === 'model') {
                    postProcessModelTurn(lastEntryIndex, lastEntry.text);
                    if (outputAudioContext && currentModelAudioChunks.length > 0) {
                        const fullAudio = concatenateAudioBuffers(currentModelAudioChunks, outputAudioContext);
                        lastEntry.audioBuffer = fullAudio;
                        currentModelAudioChunks = []; // Reset for next turn
                    }
                }
            }
        }
    }

    renderTranscript();

    const base64Audio = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
    if (base64Audio && outputAudioContext) {
        nextStartTime = Math.max(nextStartTime, outputAudioContext.currentTime);
        const audioBuffer = await decodeAudioData(decode(base64Audio), outputAudioContext, OUTPUT_SAMPLE_RATE, 1);
        currentModelAudioChunks.push(audioBuffer);
        const source = outputAudioContext.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(outputAudioContext.destination);
        source.addEventListener('ended', () => audioSources.delete(source));
        source.start(nextStartTime);
        nextStartTime += audioBuffer.duration;
        audioSources.add(source);
    }
    
    if (message.serverContent?.interrupted) {
        audioSources.forEach(source => source.stop());
        audioSources.clear();
        nextStartTime = 0;
        console.log("Model output was interrupted.");
    }
}

async function startConversation() {
    if (!isKeySelected) {
        setErrorMessage("Please select an API key before starting.");
        updateStatus(SessionStatus.ERROR);
        return;
    }

    setErrorMessage(null);
    transcript = [];
    renderTranscript();
    updateStatus(SessionStatus.CONNECTING);

    const apiKey = process.env.API_KEY;
    if (!apiKey) {
        setErrorMessage("API key not found. Please select a valid API key.");
        updateStatus(SessionStatus.ERROR);
        isKeySelected = false;
        updateFooter();
        return;
    }

    try {
        const ai = new GoogleGenAI({ apiKey });
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });

        inputAudioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: INPUT_SAMPLE_RATE });
        outputAudioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: OUTPUT_SAMPLE_RATE });

        if (keepAliveInterval) clearInterval(keepAliveInterval);
        keepAliveInterval = setInterval(() => {
            if (inputAudioContext?.state === 'suspended') {
                console.log('Input audio context suspended, resuming...');
                inputAudioContext.resume();
            }
            if (outputAudioContext?.state === 'suspended') {
                console.log('Output audio context suspended, resuming...');
                outputAudioContext.resume();
            }
        }, 3000);

        sessionPromise = ai.live.connect({
            model: 'gemini-2.5-flash-native-audio-preview-09-2025',
            callbacks: {
                onopen: () => {
                    updateStatus(SessionStatus.LISTENING);
                    const inputSource = inputAudioContext.createMediaStreamSource(mediaStream);
                    scriptProcessor = inputAudioContext.createScriptProcessor(SCRIPT_PROCESSOR_BUFFER_SIZE, 1, 1);
                    scriptProcessor.onaudioprocess = (audioProcessingEvent) => {
                        const inputData = audioProcessingEvent.inputBuffer.getChannelData(0);
                        const pcmBlob = createBlob(inputData);
                        sessionPromise?.then((session) => session.sendRealtimeInput({ media: pcmBlob }));
                    };
                    inputSource.connect(scriptProcessor);
                    scriptProcessor.connect(inputAudioContext.destination);
                    
                    if (sessionKeepAliveInterval) clearInterval(sessionKeepAliveInterval);
                    sessionKeepAliveInterval = setInterval(() => {
                        const silentAudio = new Float32Array(128).fill(0);
                        const silentBlob = createBlob(silentAudio);
                        sessionPromise?.then((session) => {
                            console.log('Sending session keep-alive ping.');
                            session.sendRealtimeInput({ media: silentBlob });
                        });
                    }, 50000);
                },
                onmessage: handleOnMessage,
                onerror: (e) => {
                    console.error("Session error:", e);
                    let message = 'An unknown error occurred during the session.';
                    if (e.message) {
                        const lowerCaseMessage = e.message.toLowerCase();
                        if (lowerCaseMessage.includes('network error') || lowerCaseMessage.includes('requested entity was not found')) {
                            message = 'Connection lost. This might be due to an invalid API key or network issue. Please select your key again.';
                            isKeySelected = false;
                        } else if (lowerCaseMessage.includes('internal error')) {
                            message = 'An internal server error occurred. This may be a temporary issue. Please try again.';
                        } else {
                            message = e.message;
                        }
                    }
                    setErrorMessage(message);
                    updateStatus(SessionStatus.ERROR);
                    stopConversation();
                },
                onclose: () => {
                    console.log("Session closed.");
                    stopConversation();
                    if (sessionStatus !== SessionStatus.ERROR) {
                        updateStatus(SessionStatus.IDLE);
                    }
                },
            },
            config: {
                responseModalities: [Modality.AUDIO],
                inputAudioTranscription: {},
                outputAudioTranscription: {},
                speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Puck' } } },
                systemInstruction: 'You are Gemini, a friendly and helpful multilingual AI assistant. Your goal is to have a natural, long-running conversation. Always respond in the same language the user is speaking. Keep your responses concise. If the user pauses for a few moments, feel free to ask a question to keep the conversation going.',
            },
        });

        await sessionPromise;
    } catch (error) {
        console.error("Failed to start conversation:", error);
        let message = "An unknown error occurred while starting.";
        if (error instanceof Error && error.message) {
            const lowerCaseMessage = error.message.toLowerCase();
             if (lowerCaseMessage.includes('network error') || lowerCaseMessage.includes('requested entity was not found')) {
                message = 'Connection failed. This is often due to an invalid API key. Please select your key again.';
                isKeySelected = false;
            } else if (lowerCaseMessage.includes('internal error')) {
                message = 'An internal server error occurred while starting. This may be a temporary issue. Please try again.';
            } else {
                message = error.message;
            }
        }
        setErrorMessage(message);
        updateStatus(SessionStatus.ERROR);
        await stopConversation();
    }
}

async function handleSelectKey() {
    await window.aistudio?.openSelectKey();
    isKeySelected = true;
    setErrorMessage(null);
    updateFooter();
}

// --- Initialization ---

async function initializeApp() {
    const setViewportHeight = () => {
        document.documentElement.style.setProperty('--vh', `${window.innerHeight * 0.01}px`);
    };
    window.addEventListener('resize', setViewportHeight);
    setViewportHeight(); // Set initial value

    if (window.aistudio && await window.aistudio.hasSelectedApiKey()) {
        isKeySelected = true;
    }
    updateStatus(SessionStatus.IDLE);
}

document.addEventListener('DOMContentLoaded', initializeApp);