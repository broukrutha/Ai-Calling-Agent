// Browser speech is optional. A transcript always requires review before sending.
function enableSpeech({mic, play, status, input, language, latest}) {
  const Recognizer = window.SpeechRecognition || window.webkitSpeechRecognition;
  let active = null, speaking = null;
  function stop() {
    const listener = active;
    active = null;
    if (listener) listener.abort();
    if (speaking) window.speechSynthesis.cancel();
    speaking = null;
    mic.textContent = "Speak";
    play.textContent = "Listen";
  }
  mic.disabled = !Recognizer;
  play.disabled = !window.speechSynthesis;
  if (!Recognizer) status.textContent = "Microphone recognition unavailable here. Type instead.";
  mic.onclick = () => {
    const wasListening = !!active;
    stop();
    if (wasListening) { status.textContent = "Recording stopped."; return; }
    try {
      const recognition = active = new Recognizer();
      recognition.lang = language();
      recognition.interimResults = false;
      recognition.continuous = false;
      recognition.onresult = e => {
        if (active !== recognition) return;
        input.value = e.results[0][0].transcript.slice(0,input.maxLength);
        status.textContent = "Review your words, then press Send.";
        input.focus();
      };
      recognition.onerror = () => {
        if (active === recognition) status.textContent = "No audio captured. Check microphone access or type.";
      };
      recognition.onend = () => {
        if (active !== recognition) return;
        active = null;
        mic.textContent = "Speak";
        if (status.textContent === "Listening…") status.textContent = "Try again or type.";
      };
      recognition.start();
      mic.textContent = "Stop mic";
      status.textContent = "Listening…";
    } catch {
      stop();
      status.textContent = "Microphone unavailable. Type instead.";
    }
  };
  play.onclick = () => {
    const wasPlaying = !!speaking;
    stop();
    if (wasPlaying) {status.textContent = ""; return;}
    const text = latest();
    if (!text) {status.textContent = "No reply to read yet."; return;}
    const msg = speaking = new SpeechSynthesisUtterance(text);
    msg.lang = /[\u0b80-\u0bff]/.test(text) ? "ta-IN" : /[\u0900-\u097f]/.test(text) ? "hi-IN" : "en-IN";
    msg.onend = msg.onerror = e => {
      if (speaking !== msg) return;
      speaking = null;
      play.textContent = "Listen";
      status.textContent = e.error ? "Playback unavailable for this language." : "";
    };
    status.textContent = "Playing latest reply…";
    play.textContent = "Stop audio";
    window.speechSynthesis.speak(msg);
  };
  window.addEventListener("pagehide", stop);
  return stop;
}
