import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata

from kivy.config import Config

from kivy.utils import platform

IS_ANDROID = platform == "android"
if not IS_ANDROID:
    Config.set("graphics", "width", "360")
    Config.set("graphics", "height", "640")
    Config.set("graphics", "resizable", False)

from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import Color, Ellipse, Line, Rectangle, RoundedRectangle
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.uix.textinput import TextInput
from kivy.uix.widget import Widget

try:
    from llama_cpp import Llama
except ImportError as exc:  # pragma: no cover
    Llama = None
    LLAMA_IMPORT_ERROR = exc
else:
    LLAMA_IMPORT_ERROR = None

if IS_ANDROID:
    try:
        from jnius import PythonJavaClass, autoclass, java_method
    except ImportError as exc:  # pragma: no cover - depends on Android packaging
        ANDROID_TTS_IMPORT_ERROR = exc
    else:
        ANDROID_TTS_IMPORT_ERROR = None

        class _TtsInitListener(PythonJavaClass):
            __javainterfaces__ = ["android/speech/tts/TextToSpeech$OnInitListener"]
            __javacontext__ = "app"

            def __init__(self, ready, status):
                super().__init__()
                self.ready = ready
                self.status = status

            @java_method("(I)V")
            def onInit(self, status):
                self.status.append(status)
                self.ready.set()

        class _TtsCompletionListener(PythonJavaClass):
            __javainterfaces__ = [
                "android/speech/tts/TextToSpeech$OnUtteranceCompletedListener"
            ]
            __javacontext__ = "app"

            def __init__(self, utterance_id, completed):
                super().__init__()
                self.utterance_id = utterance_id
                self.completed = completed

            @java_method("(Ljava/lang/String;)V")
            def onUtteranceCompleted(self, utterance_id):
                if utterance_id == self.utterance_id:
                    self.completed.set()

APP_DIR = os.path.dirname(os.path.abspath(__file__))
RELIGION_QUESTION_PATTERN = re.compile(
    r"\b(?:religion|religious|prophet|islam|muslim|muhammad|mohammed|mohamed|"
    r"quran|qur'an|bible|christian|christianity|jesus|allah|judaism|jewish|"
    r"hinduism|buddhism|torah|church|mosque|prayer)\b",
    re.IGNORECASE,
)
RELIGION_REFUSAL = "I'm an AI model, so I'm not able to answer questions about religion."
ARABIC_TEXT_PATTERN = re.compile(
    r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]"
)


class ArabicBlockingTextInput(TextInput):
    def __init__(self, on_arabic_input=None, **kwargs):
        super().__init__(**kwargs)
        self.on_arabic_input = on_arabic_input

    def insert_text(self, substring, from_undo=False):
        if ARABIC_TEXT_PATTERN.search(substring):
            if self.on_arabic_input is not None:
                self.on_arabic_input()
            return
        return super().insert_text(substring, from_undo)


class HomeApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = None
        self.model_lock = threading.Lock()
        self.messages = None
        self.scroll_view = None
        self.prompt_input = None
        self.send_button = None
        self.is_generating = False
        self.speech_token = 0
        self.speech_button = None
        self.speech_process = None
        self.arabic_warning_label = None
        self.arabic_warning_event = None
        self.speech_lock = threading.Lock()
        self.tts_lock = threading.Lock()
        self.tts_engine = None
        self.tts_init_listener = None
        self.tts_completion_listener = None
        self.tts_ready = False
        self.app_stopping = False

    def on_stop(self):
        self.app_stopping = True
        self.speech_token += 1

        with self.speech_lock:
            process = self.speech_process
            self.speech_process = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()

        if IS_ANDROID and not self.tts_lock.acquire(timeout=0.5):
            threading.Thread(
                target=self._shutdown_android_tts,
                daemon=True,
            ).start()
            return
        if IS_ANDROID:
            try:
                self._release_android_tts()
            finally:
                self.tts_lock.release()

    def _shutdown_android_tts(self):
        with self.tts_lock:
            self._release_android_tts()

    def _release_android_tts(self):
        engine = self.tts_engine
        self.tts_engine = None
        self.tts_ready = False
        self.tts_init_listener = None
        self.tts_completion_listener = None
        if engine is None:
            return
        try:
            engine.stop()
        except Exception as exc:
            print(f"Could not stop Android speech during app shutdown: {exc}")
        try:
            engine.shutdown()
        except Exception as exc:
            print(f"Could not release Android speech engine: {exc}")

    def build(self):
        root = BoxLayout(orientation="vertical", size_hint=(1, 1))
        with root.canvas.before:
            Color(0.96, 0.98, 0.99, 1)
            self.root_bg = RoundedRectangle(pos=root.pos, size=root.size, radius=[0])

        def update_root_bg(instance, _value):
            self.root_bg.pos = instance.pos
            self.root_bg.size = instance.size

        root.bind(pos=update_root_bg, size=update_root_bg)

        conversation = ScrollView(
            size_hint=(1, 1),
            do_scroll_x=False,
            bar_width=dp(3),
            scroll_type=["bars", "content"],
        )
        self.messages = BoxLayout(
            orientation="vertical",
            size_hint_y=None,
            spacing=dp(12),
            padding=(dp(12), dp(20), dp(12), dp(16)),
        )
        self.messages.bind(minimum_height=self.messages.setter("height"))
        conversation.add_widget(self.messages)
        self.scroll_view = conversation
        root.add_widget(conversation)

        composer = BoxLayout(
            size_hint_y=None,
            height=dp(68),
            padding=(dp(12), dp(8), dp(10), dp(10)),
            spacing=dp(8),
            pos_hint={"x": 0},
        )
        with composer.canvas.before:
            Color(1, 1, 1, 1)
            self.composer_bg = RoundedRectangle(pos=composer.pos, size=composer.size, radius=[0])

        def update_composer_bg(instance, _value):
            self.composer_bg.pos = instance.pos
            self.composer_bg.size = instance.size

        composer.bind(pos=update_composer_bg, size=update_composer_bg)

        input_shell = BoxLayout(size_hint_x=1, padding=(dp(10), dp(7), dp(8), dp(7)))
        with input_shell.canvas.before:
            Color(0.94, 0.96, 0.98, 1)
            self.input_rect = RoundedRectangle(pos=input_shell.pos, size=input_shell.size, radius=[dp(22)])

        def update_input_shell(instance, _value):
            self.input_rect.pos = instance.pos
            self.input_rect.size = instance.size

        input_shell.bind(pos=update_input_shell, size=update_input_shell)

        self.prompt_input = ArabicBlockingTextInput(
            on_arabic_input=self.show_arabic_warning,
            hint_text="Message...",
            font_size="15sp",
            foreground_color=(0.12, 0.28, 0.58, 1),
            hint_text_color=(0.42, 0.55, 0.7, 1),
            background_normal="",
            background_active="",
            background_color=(0, 0, 0, 0),
            cursor_color=(0.12, 0.35, 0.77, 1),
            multiline=False,
            size_hint=(1, 1),
        )
        input_shell.add_widget(self.prompt_input)

        self.send_button = Button(
            text="",
            size_hint=(None, None),
            width=dp(28),
            height=dp(28),
            background_normal="",
            background_color=(0, 0, 0, 0),
            color=(0.18, 0.18, 0.18, 1),
        )

        with self.send_button.canvas.before:
            Color(0.2, 0.57, 0.94, 1)
            self.send_ellipse = Ellipse(pos=self.send_button.pos, size=self.send_button.size)

        def update_send(instance, _value):
            self.send_ellipse.pos = instance.pos
            self.send_ellipse.size = instance.size

        self.send_button.bind(pos=update_send, size=update_send)

        send_icon = Image(
            source=os.path.join(APP_DIR, "send-icon.png"),
            size_hint=(None, None),
            size=(dp(16), dp(16)),
        )

        def update_send_icon(instance, _value):
            send_icon.center = instance.center

        self.send_button.bind(pos=update_send_icon, size=update_send_icon)
        update_send_icon(self.send_button, None)
        self.send_button.add_widget(send_icon)

        def on_send_press(instance):
            self.reply_to_prompt()

        self.send_button.bind(on_release=on_send_press)

        composer.add_widget(input_shell)
        composer.add_widget(self.send_button)

        self.arabic_warning_label = Label(
            text="",
            size_hint_y=None,
            height=0,
            opacity=0,
            color=(0.78, 0.16, 0.16, 1),
            font_size="12sp",
        )
        root.add_widget(self.arabic_warning_label)
        root.add_widget(composer)
        Clock.schedule_once(lambda _dt: self.load_model(), 0.1)
        return root

    def show_arabic_warning(self):
        label = self.arabic_warning_label
        if label is None:
            return

        label.text = "Hi, don't write in Arabic."
        label.height = dp(24)
        label.opacity = 1
        if self.arabic_warning_event is not None:
            self.arabic_warning_event.cancel()
        self.arabic_warning_event = Clock.schedule_once(
            self._hide_arabic_warning, 2
        )

    def _hide_arabic_warning(self, _dt):
        if self.arabic_warning_label is not None:
            self.arabic_warning_label.height = 0
            self.arabic_warning_label.opacity = 0
        self.arabic_warning_event = None

    def add_message(self, text, is_user, speakable=False):
        text_color = (0.08, 0.25, 0.66, 1)
        bubble_color = (0.89, 0.94, 1, 1) if not is_user else (0.82, 0.91, 1, 1)
        max_bubble_width = min(dp(300), max(dp(150), Window.width - dp(94)))
        label_width = max_bubble_width - dp(24)

        message_label = Label(
            text=text,
            color=text_color,
            font_size="14sp",
            halign="left",
            valign="top",
            text_size=(label_width, None),
            size_hint=(None, None),
        )
        message_label.texture_update()
        message_label.size = (
            label_width,
            max(message_label.texture_size[1], dp(20)),
        )

        bubble = BoxLayout(
            size_hint=(None, None),
            width=max_bubble_width,
            height=message_label.height + dp(20),
            padding=(dp(12), dp(10), dp(12), dp(10)),
        )
        with bubble.canvas.before:
            Color(*bubble_color)
            bubble.background = RoundedRectangle(
                pos=bubble.pos,
                size=bubble.size,
                radius=[dp(15)],
            )

        def update_bubble(instance, _value):
            instance.background.pos = instance.pos
            instance.background.size = instance.size

        bubble.bind(pos=update_bubble, size=update_bubble)
        bubble.add_widget(message_label)

        row = BoxLayout(
            size_hint_y=None,
            height=bubble.height,
        )

        message_row = BoxLayout(
            size_hint=(1, None),
            height=bubble.height,
            spacing=dp(8),
        )
        if is_user:
            message_row.add_widget(Widget())
            message_row.add_widget(bubble)
            message_row.add_widget(self.create_avatar(is_user=True))
        else:
            message_row.add_widget(self.create_avatar(is_user=False))
            message_row.add_widget(bubble)
            message_row.add_widget(Widget())

        if speakable:
            speak_button = self.create_speak_button(text)
            action_row = BoxLayout(
                size_hint=(1, None),
                height=dp(50),
                spacing=dp(6),
            )
            if self._is_arabic_text(text):
                action_row.add_widget(Widget())
                action_row.add_widget(speak_button)
            else:
                action_row.add_widget(Widget(size_hint_x=None, width=dp(44)))
                action_row.add_widget(speak_button)

            message_stack = BoxLayout(
                orientation="vertical",
                size_hint=(1, None),
                height=message_row.height + action_row.height + dp(6),
                spacing=dp(6),
            )
            message_stack.add_widget(message_row)
            message_stack.add_widget(action_row)
            row.height = message_stack.height
            row.add_widget(message_stack)
        else:
            row.add_widget(message_row)

        self.messages.add_widget(row)
        Clock.schedule_once(self.scroll_to_latest, 0)

    def create_speak_button(self, response):
        is_arabic = self._is_arabic_text(response)
        button = Button(
            text="",
            size_hint=(None, None),
            size=(dp(48), dp(48)),
            padding=(0, 0),
            color=(1, 1, 1, 1),
            background_normal="",
            background_down="",
            background_color=(0, 0, 0, 0),
        )
        with button.canvas.before:
            button.speech_shadow_color = Color(0.12, 0.35, 0.77, 0.16)
            button.speech_shadow = RoundedRectangle(radius=[dp(16)])
            button.speech_fill_color = Color(1, 1, 1, 1)
            button.speech_background = RoundedRectangle(radius=[dp(16)])
            button.speech_border_color = Color(0.12, 0.35, 0.77, 0.9)
            button.speech_border = Line(width=dp(1), rectangle=(0, 0, 0, 0))

        button.speech_icon = PixelSpeakerIcon(
            size_hint=(None, None),
            size=(dp(24), dp(24)),
        )
        button.speech_arabic = is_arabic
        button.speech_state = "idle"
        button.accessible_text = "\u0627\u0633\u062a\u0645\u0639" if is_arabic else "Listen"
        button.add_widget(button.speech_icon)

        def update_button(instance, _value):
            button.speech_shadow.pos = (
                instance.x + dp(2),
                instance.y - dp(2) if instance.state != "down" else instance.y,
            )
            button.speech_shadow.size = instance.size
            button.speech_background.pos = instance.pos
            button.speech_background.size = instance.size
            button.speech_border.rectangle = (
                instance.x,
                instance.y,
                instance.width,
                instance.height,
            )
            button.speech_icon.center = (
                instance.center_x,
                instance.center_y - dp(1) if instance.state == "down" else instance.center_y,
            )
            button.speech_shadow_color.rgba = (
                (0.12, 0.35, 0.77, 0.16)
                if instance.state != "down"
                else (0, 0, 0, 0)
            )
            button.speech_fill_color.rgba = (
                (0.9, 0.94, 1, 1) if instance.state == "down" else (1, 1, 1, 1)
            )

        button.bind(pos=update_button, size=update_button)
        button.bind(state=update_button)
        update_button(button, None)
        button.bind(
            on_release=lambda _instance: self.toggle_speech(response, button)
        )
        return button

    def toggle_speech(self, response, button):
        if self.app_stopping:
            return
        if self.speech_button is not None:
            if self.speech_button is button:
                self.stop_speaking()
                return
            self.stop_speaking()

        if not response.strip():
            self._update_speech_button(button, "empty")
            Clock.schedule_once(
                lambda _dt: self.reset_speech_button(button), 2
            )
            return

        self.speech_token += 1
        token = self.speech_token
        self.speech_button = button
        self._update_speech_button(button, "loading")
        threading.Thread(
            target=self._speak_worker,
            args=(response, token),
            daemon=True,
        ).start()

    def stop_speaking(self):
        if self.speech_button is None:
            return

        self.speech_token += 1
        button = self.speech_button
        self.speech_button = None
        with self.speech_lock:
            process = self.speech_process
            self.speech_process = None
        if process is not None and process.poll() is None:
            process.terminate()

        if IS_ANDROID and self.tts_ready:
            with self.tts_lock:
                try:
                    self.tts_engine.stop()
                except Exception as exc:
                    print(f"Could not stop Android speech: {exc}")
                    self._update_speech_button(button, "error")
                    Clock.schedule_once(
                        lambda _dt: self.reset_speech_button(button), 4
                    )
                    return
        self.reset_speech_button(button)

    def reset_speech_button(self, button):
        self._update_speech_button(button, "idle")

    def _update_speech_button(self, button, state):
        labels = {
            "idle": ("\u0627\u0633\u062a\u0645\u0639", "Listen"),
            "loading": ("\u062c\u0627\u0631\u064d \u0627\u0644\u062a\u062d\u0636\u064a\u0631...", "Loading speech..."),
            "speaking": ("\u062c\u0627\u0631\u064d \u0627\u0644\u062a\u062d\u062f\u062b...", "Stop speaking"),
            "empty": ("\u0644\u0627 \u064a\u0648\u062c\u062f \u0646\u0635", "No text to read"),
            "error": ("\u063a\u064a\u0631 \u0645\u062a\u0627\u062d", "Speech unavailable"),
        }
        button.speech_state = state
        button.accessible_text = labels[state][0 if button.speech_arabic else 1]
        button.speech_icon.set_mode(
            "loading" if state == "loading" else "speaking" if state == "speaking" else "speaker"
        )
        button.speech_border_color.rgba = (
            (1, 0.25, 0.12, 0.65) if state == "error" else (0.12, 0.35, 0.77, 0.9)
        )
        button.speech_icon.set_error(state == "error")

    def _set_speech_state(self, token, text):
        if token == self.speech_token and self.speech_button is not None:
            state = "speaking" if text == "Stop Speaking" else "loading"
            self._update_speech_button(self.speech_button, state)

    def _finish_speech(self, token, error=None):
        if token != self.speech_token:
            return

        button = self.speech_button
        self.speech_button = None
        if button is None:
            return
        if error:
            self._update_speech_button(button, "error")
            Clock.schedule_once(
                lambda _dt: self.reset_speech_button(button), 4
            )
        else:
            self.reset_speech_button(button)

    def _speak_worker(self, response, token):
        try:
            if self.app_stopping or token != self.speech_token:
                return
            if IS_ANDROID:
                self._speak_android(response, token)
            elif os.name == "nt":
                self._speak_windows(response, token)
            else:
                raise RuntimeError("Offline speech is unavailable on this platform.")
        except Exception as exc:
            print(f"Offline speech error: {exc}")
            error = str(exc)
            if "offline" in error.lower() and "arabic" in error.lower():
                error = "No offline Arabic voice"
            elif "offline" in error.lower() and "english" in error.lower():
                error = "No offline English voice"
            elif "only arabic and english" in error.lower():
                error = "Unsupported language"
            elif "platform" in error.lower():
                error = "Speech unavailable"
            elif "unavailable" in error.lower() or "failed to load" in error.lower():
                error = "Speech engine unavailable"
            else:
                error = "Speech playback failed"
            Clock.schedule_once(
                lambda _dt, message=error: self._finish_speech(token, message),
                0,
            )
        else:
            Clock.schedule_once(lambda _dt: self._finish_speech(token), 0)

    def _speak_windows(self, response, token):
        powershell = shutil.which("powershell.exe")
        if powershell is None:
            raise RuntimeError("Windows PowerShell is unavailable.")

        language = self._speech_language(response)
        script = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
$text = [Console]::In.ReadToEnd()
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $language = 'LANGUAGE'
    $languageName = 'LANGUAGE_NAME'
    $voice = $synth.GetInstalledVoices() |
        Where-Object { $_.VoiceInfo.Culture.Name -like "$language*" } |
        Select-Object -First 1
    if ($null -eq $voice) {
        throw "No offline $languageName voice is installed."
    }
    $synth.SelectVoice($voice.VoiceInfo.Name)
    $synth.SetOutputToDefaultAudioDevice()
    [Console]::Out.WriteLine('__SPEECH_READY__')
    $synth.Speak($text)
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 2
} finally {
    $synth.Dispose()
}
""".replace("LANGUAGE_NAME", "Arabic" if language == "ar" else "English")
        script = script.replace("LANGUAGE", language)
        startup_info = subprocess.STARTUPINFO()
        startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        process = subprocess.Popen(
            [
                powershell,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            startupinfo=startup_info,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        with self.speech_lock:
            if token != self.speech_token:
                process.terminate()
                process.wait()
                return
            self.speech_process = process

        try:
            process.stdin.write(response.encode("utf-8"))
            process.stdin.close()
            ready = process.stdout.readline().strip() == b"__SPEECH_READY__"
            if ready and token == self.speech_token:
                Clock.schedule_once(
                    lambda _dt: self._set_speech_state(token, "Stop Speaking"), 0
                )
            remaining_output = process.stdout.read()
            error_output = process.stderr.read()
            return_code = process.wait()
            if token != self.speech_token:
                return
            if not ready or return_code != 0:
                error = error_output.decode("utf-8", errors="replace").strip()
                if not error:
                    error = remaining_output.decode("utf-8", errors="replace").strip()
                raise RuntimeError(error or "The local speech engine failed.")
        finally:
            with self.speech_lock:
                if self.speech_process is process:
                    self.speech_process = None

    def _speak_android(self, response, token):
        if ANDROID_TTS_IMPORT_ERROR is not None:
            raise RuntimeError("Android's local speech engine is unavailable.")

        language = self._speech_language(response)
        engine = self._get_android_tts()
        if token != self.speech_token:
            return
        with self.tts_lock:
            if token != self.speech_token:
                return
            locale = autoclass("java.util.Locale").forLanguageTag(language)
            text_to_speech = autoclass("android.speech.tts.TextToSpeech")
            language_status = engine.setLanguage(locale)
            if language_status in (
                text_to_speech.LANG_MISSING_DATA,
                text_to_speech.LANG_NOT_SUPPORTED,
            ):
                language_name = "Arabic" if language == "ar" else "English"
                raise RuntimeError(f"No offline {language_name} voice is supported.")

            voices = engine.getVoices()
            iterator = voices.iterator()
            offline_voice = None
            while iterator.hasNext():
                voice = iterator.next()
                if (
                    voice.getLocale().getLanguage() == language
                    and not voice.isNetworkConnectionRequired()
                ):
                    offline_voice = voice
                    break
            if offline_voice is None:
                language_name = "Arabic" if language == "ar" else "English"
                raise RuntimeError(f"No offline {language_name} voice is installed.")
            engine.setVoice(offline_voice)

            completed = threading.Event()
            utterance_id = f"answer-{token}"
            listener = _TtsCompletionListener(utterance_id, completed)
            self.tts_completion_listener = listener
            engine.setOnUtteranceCompletedListener(listener)
            params = autoclass("android.os.Bundle")()
            status = engine.speak(
                response,
                text_to_speech.QUEUE_FLUSH,
                params,
                utterance_id,
            )
            if status == text_to_speech.ERROR:
                raise RuntimeError("Android's local speech engine failed to start.")

        Clock.schedule_once(
            lambda _dt: self._set_speech_state(token, "Stop Speaking"), 0
        )
        started_at = time.monotonic()
        while not completed.wait(0.1):
            if token != self.speech_token:
                return
            if (
                time.monotonic() - started_at > 1
                and not engine.isSpeaking()
            ):
                raise RuntimeError("Android speech playback stopped unexpectedly.")

    @staticmethod
    def _is_arabic_text(response):
        return bool(ARABIC_TEXT_PATTERN.search(response))

    @staticmethod
    def _speech_language(response):
        if HomeApp._is_arabic_text(response):
            return "ar"
        if any(
            char.isalpha() and "LATIN" not in unicodedata.name(char, "")
            for char in response
        ):
            raise RuntimeError("Only Arabic and English speech is supported.")
        return "en"

    def _get_android_tts(self):
        with self.tts_lock:
            if self.tts_engine is not None:
                return self.tts_engine

            text_to_speech = autoclass("android.speech.tts.TextToSpeech")
            activity = autoclass("org.kivy.android.PythonActivity").mActivity
            ready = threading.Event()
            status = []
            listener = _TtsInitListener(ready, status)
            engine = text_to_speech(activity, listener)
            self.tts_engine = engine
            self.tts_init_listener = listener
            if not ready.wait(20):
                engine.shutdown()
                self.tts_engine = None
                self.tts_init_listener = None
                raise RuntimeError("Android's local speech engine timed out.")
            if not status or status[0] != text_to_speech.SUCCESS:
                engine.shutdown()
                self.tts_engine = None
                self.tts_init_listener = None
                raise RuntimeError("Android's local speech engine failed to load.")
            self.tts_ready = True
            return engine

    def create_avatar(self, is_user):
        avatar = Widget(
            size_hint=(None, None),
            size=(dp(36), dp(36)),
            pos_hint={"top": 1},
        )
        with avatar.canvas:
            Color(0.22, 0.59, 0.96, 1)
            avatar.outer = Ellipse(pos=avatar.pos, size=avatar.size)
            if is_user:
                Color(1, 1, 1, 1)
                avatar.head = Ellipse(size=(dp(10), dp(10)))
                avatar.body = Ellipse(size=(dp(19), dp(10)))
            else:
                Color(0.53, 0.82, 1, 1)
                avatar.inner = Ellipse()
                Color(0.04, 0.2, 0.39, 1)
                avatar.face = RoundedRectangle(radius=[dp(6)])
                Color(1, 1, 1, 1)
                avatar.left_eye = Ellipse(size=(dp(3), dp(3)))
                avatar.right_eye = Ellipse(size=(dp(3), dp(3)))

        def update_avatar(instance, _value):
            x, y = instance.pos
            width, height = instance.size
            instance.outer.pos = instance.pos
            instance.outer.size = instance.size
            if is_user:
                instance.head.pos = (x + width * 0.36, y + height * 0.56)
                instance.body.pos = (x + width * 0.24, y + height * 0.19)
            else:
                instance.inner.pos = (x + width * 0.14, y + height * 0.14)
                instance.inner.size = (width * 0.72, height * 0.72)
                instance.face.pos = (x + width * 0.24, y + height * 0.32)
                instance.face.size = (width * 0.52, height * 0.38)
                instance.left_eye.pos = (x + width * 0.36, y + height * 0.47)
                instance.right_eye.pos = (x + width * 0.57, y + height * 0.47)

        avatar.bind(pos=update_avatar, size=update_avatar)
        update_avatar(avatar, None)
        return avatar

    def scroll_to_latest(self, _dt):
        if self.scroll_view:
            self.scroll_view.scroll_y = 0

    def load_model(self):
        threading.Thread(target=self._load_model_worker, daemon=True).start()

    def _load_model_worker(self):
        if IS_ANDROID and Llama is None:
            message = (
                "The Android chat interface is ready, but this APK does not include "
                "an Android-compatible llama.cpp backend, so the local model cannot "
                "run yet."
            )
            Clock.schedule_once(lambda _dt: self.add_message(message, is_user=False), 0)
            return

        model_path = os.path.join(APP_DIR, "qwen2.5-0.5b-instruct-q4_k_m.gguf")
        if not os.path.isfile(model_path):
            Clock.schedule_once(
                lambda _dt: self.add_message("Model file not found.", is_user=False),
                0,
            )
            return

        if Llama is None:
            message = (
                "Could not load llama-cpp-python. Run:\n"
                f'"{sys.executable}" -m pip install -r requirements.txt\n\n'
                f"App is running with: {sys.executable}\n"
                f"Details: {LLAMA_IMPORT_ERROR}"
            )
            Clock.schedule_once(lambda _dt: self.add_message(message, is_user=False), 0)
            return

        try:
            model = Llama(
                model_path=model_path,
                n_ctx=1024 if IS_ANDROID else 2048,
                n_threads=(
                    min(2, os.cpu_count() or 1)
                    if IS_ANDROID
                    else max(1, (os.cpu_count() or 1) // 2)
                ),
                n_batch=128 if IS_ANDROID else 512,
                verbose=False,
            )
            Clock.schedule_once(lambda _dt: self._set_model(model), 0)
        except Exception as exc:  # pragma: no cover - runtime dependent
            error_message = f"Model load error: {exc}"
            Clock.schedule_once(
                lambda _dt: self.add_message(error_message, is_user=False),
                0,
            )

    def _set_model(self, model):
        self.model = model

    def reply_to_prompt(self):
        if self.is_generating:
            return

        text = (self.prompt_input.text or "").strip()
        if not text:
            return
        if self._is_arabic_text(text):
            self.show_arabic_warning()
            return

        self.is_generating = True
        self.prompt_input.text = ""
        self.add_message(text, is_user=True)
        self.add_message("Thinking...", is_user=False)
        self.send_button.disabled = True
        self.prompt_input.disabled = True

        thread = threading.Thread(target=self.generate_reply, args=(text,), daemon=True)
        thread.start()

    def generate_reply(self, text):
        try:
            if RELIGION_QUESTION_PATTERN.search(text):
                result = RELIGION_REFUSAL
            elif self.model is None:
                result = "The local model is not ready yet."
            else:
                with self.model_lock:
                    out = self.model.create_chat_completion(
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Your name is Vision. If the user asks your name, "
                                    "say that your name is Vision. For every response, "
                                    "summarize the answer concisely: give only the key "
                                    "information, use a few short sentences or bullets, "
                                    "and avoid unnecessary detail. Keep essential context "
                                    "when it is needed to answer accurately. Answer the "
                                    "user's question normally, including ordinary requests "
                                    "about languages and translations. Do not refuse or "
                                    "replace an answer with a religion refusal unless the "
                                    "question is actually about religion."
                                ),
                            },
                            {"role": "user", "content": text},
                        ],
                        max_tokens=180,
                        temperature=0.7,
                        stop=["<|im_end|>"],
                    )
                result = out["choices"][0]["message"]["content"].strip() or "No answer returned."
        except Exception as exc:
            result = f"Error: {exc}"

        Clock.schedule_once(lambda _dt: self._finish_generation(result), 0)

    def _finish_generation(self, result):
        if self.messages.children:
            thinking_row = self.messages.children[0]
            self.messages.remove_widget(thinking_row)
        self.add_message(result, is_user=False, speakable=True)
        self.is_generating = False
        self.send_button.disabled = False
        self.prompt_input.disabled = False


class PixelSpeakerIcon(Widget):
    CORE_CELLS = (
        (4, 2), (5, 2), (3, 3), (4, 3), (5, 3),
        (1, 4), (2, 4), (3, 4), (4, 4), (5, 4),
        (0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5),
        (0, 6), (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
        (1, 7), (2, 7), (3, 7), (4, 7), (5, 7),
        (3, 8), (4, 8), (5, 8), (4, 9), (5, 9),
    )
    WAVE_CELLS = (
        (7, 4), (8, 5), (8, 6), (7, 7),
        (9, 3), (10, 4), (10, 5), (10, 6), (10, 7), (9, 8),
    )
    LOADER_CELLS = ((3, 5), (5, 5), (7, 5), (9, 5))

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mode = "speaker"
        self.frame = 0
        self.error = False
        self.animation = None
        with self.canvas:
            self.core_color = Color(0.12, 0.35, 0.77, 1)
            self.core_rects = [Rectangle() for _ in self.CORE_CELLS]
            self.wave_color = Color(0.12, 0.35, 0.77, 0.78)
            self.wave_rects = [Rectangle() for _ in self.WAVE_CELLS]
            self.loader_idle_color = Color(0.12, 0.35, 0.77, 0.3)
            self.loader_idle_rects = [Rectangle() for _ in self.LOADER_CELLS]
            self.loader_active_color = Color(0.12, 0.35, 0.77, 1)
            self.loader_active_rect = Rectangle()
        self.bind(pos=self._draw_icon, size=self._draw_icon)
        self._draw_icon()

    def set_mode(self, mode):
        self.mode = mode
        if self.animation is not None:
            self.animation.cancel()
            self.animation = None
        if mode == "loading":
            self.animation = Clock.schedule_interval(self._animate, 0.18)
        self._draw_icon()

    def set_error(self, error):
        self.error = error
        self._draw_icon()

    def _animate(self, _dt):
        if self.mode != "loading":
            return False
        self.frame = (self.frame + 1) % len(self.LOADER_CELLS)
        self._draw_icon()
        return True

    def _draw_icon(self, *_args):
        cell = dp(2)
        origin_x = self.center_x - dp(11)
        origin_y = self.center_y - dp(8)
        for rect, (column, row) in zip(self.core_rects, self.CORE_CELLS):
            rect.pos = (origin_x + column * cell, origin_y + (9 - row) * cell)
            rect.size = (cell, cell) if self.mode != "loading" else (0, 0)
        for rect, (column, row) in zip(self.wave_rects, self.WAVE_CELLS):
            rect.pos = (origin_x + column * cell, origin_y + (9 - row) * cell)
            rect.size = (cell, cell) if self.mode != "loading" else (0, 0)

        self.core_color.rgba = (
            (1, 0.28, 0.2, 0.9) if self.error else (0.12, 0.35, 0.77, 1)
        )
        self.wave_color.rgba = (
            (1, 0.28, 0.2, 0.55)
            if self.error
            else (0.12, 0.35, 0.77, 1 if self.mode == "speaking" else 0.78)
        )
        self.loader_idle_color.rgba = (
            (1, 0.28, 0.2, 0.3) if self.error else (0.12, 0.35, 0.77, 0.3)
        )
        self.loader_active_color.rgba = (
            (1, 0.28, 0.2, 1) if self.error else (0.12, 0.35, 0.77, 1)
        )
        for index, (rect, (column, row)) in enumerate(
            zip(self.loader_idle_rects, self.LOADER_CELLS)
        ):
            rect.pos = (origin_x + column * cell, origin_y + (9 - row) * cell)
            rect.size = (
                (0, 0)
                if self.mode != "loading" or index == self.frame
                else (cell, cell)
            )

        active_column, active_row = self.LOADER_CELLS[self.frame]
        self.loader_active_rect.pos = (
            origin_x + active_column * cell,
            origin_y + (9 - active_row) * cell,
        )
        self.loader_active_rect.size = (
            (cell, cell) if self.mode == "loading" else (0, 0)
        )


if __name__ == "__main__":
    HomeApp().run()