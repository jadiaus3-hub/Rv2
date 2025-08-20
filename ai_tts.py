"""
AI-based Text-to-Speech using gTTS and pyttsx3
ใช้ TTS ที่ดีกว่าแต่ไม่ต้องใช้ API key
"""

import io
import tempfile
import os
from typing import Optional

def create_tts_audio(text: str, speed: float = 1.0, lang: str = 'auto', model: str = 'Default TTS Model', pitch: float = 0.0, volume: float = 1.0) -> Optional[bytes]:
    """
    สร้างเสียงจาก TTS โดยใช้ gTTS (Google Text-to-Speech)
    ไม่ต้องใช้ API key แต่ต้องการอินเทอร์เน็ต
    """
    try:
        from gtts import gTTS
        # import pygame  # ไม่จำเป็นสำหรับ TTS
        
        # ตรวจสอบภาษาและโมเดล
        if any(char in text for char in 'กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮเแโใไะาำิีึืุูู์'):
            lang = 'th'  # ภาษาไทย
        elif lang == 'auto':
            lang = 'en'  # ภาษาอังกฤษ
        
        # ปรับภาษาตามโมเดลที่เลือก
        if 'Thai' in model:
            lang = 'th'
        elif 'English' in model:
            lang = 'en'
        
        # ปรับ slow parameter ตามโมเดลและความเร็ว
        slow_speech = speed < 0.8 or 'slow' in model.lower()
        
        # สร้างเสียงด้วย gTTS
        tts = gTTS(text=text, lang=lang, slow=slow_speech)
        
        # บันทึกไฟล์ชั่วคราว
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
            tts.save(tmp_file.name)
            
            # อ่านไฟล์กลับมา
            with open(tmp_file.name, 'rb') as audio_file:
                audio_data = audio_file.read()
            
            # ลบไฟล์ชั่วคราว
            os.unlink(tmp_file.name)
            
            return audio_data
            
    except Exception as e:
        print(f"gTTS error: {e}")
        return create_offline_tts_audio(text, speed, model, pitch, volume)

def create_offline_tts_audio(text: str, speed: float = 1.0, model: str = 'Default TTS Model', pitch: float = 0.0, volume: float = 1.0) -> Optional[bytes]:
    """
    สร้างเสียงด้วย pyttsx3 (ออฟไลน์)
    ใช้ TTS engine ของระบบปฏิบัติการ
    """
    try:
        import pyttsx3
        import tempfile
        import os
        
        # สร้าง TTS engine
        engine = pyttsx3.init()
        
        # ตั้งค่าความเร็ว
        rate = engine.getProperty('rate')
        if rate is not None:
            engine.setProperty('rate', int(float(rate) * speed))
        
        # ตั้งค่าเสียงตามโมเดลที่เลือก
        voices = engine.getProperty('voices')
        selected_voice = None
        
        if voices:
            for voice in voices:
                if voice and hasattr(voice, 'name') and hasattr(voice, 'id'):
                    voice_name = voice.name.lower()
                    voice_id = voice.id.lower()
                    
                    # เลือกเสียงตามโมเดล
                    if 'Thai Female' in model and ('female' in voice_name or 'woman' in voice_name):
                        selected_voice = voice.id
                        break
                    elif 'Thai Male' in model and ('male' in voice_name or 'man' in voice_name):
                        selected_voice = voice.id
                        break
                    elif 'English Female' in model and ('female' in voice_name or 'woman' in voice_name) and 'en' in voice_id:
                        selected_voice = voice.id
                        break
                    elif 'English Male' in model and ('male' in voice_name or 'man' in voice_name) and 'en' in voice_id:
                        selected_voice = voice.id
                        break
                    elif 'thai' in voice_name or 'th' in voice_id:
                        selected_voice = voice.id  # fallback สำหรับภาษาไทย
            
            # ตั้งค่าเสียงที่เลือก
            if selected_voice:
                engine.setProperty('voice', selected_voice)
        
        # บันทึกเป็นไฟล์ชั่วคราว
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            engine.save_to_file(text, tmp_file.name)
            engine.runAndWait()
            
            # อ่านไฟล์กลับมา
            try:
                with open(tmp_file.name, 'rb') as audio_file:
                    audio_data = audio_file.read()
                
                # ลบไฟล์ชั่วคราว
                os.unlink(tmp_file.name)
                
                if len(audio_data) > 44:  # ตรวจสอบว่ามีข้อมูลเสียงจริง
                    return audio_data
                else:
                    return None
                    
            except Exception as file_error:
                print(f"File reading error: {file_error}")
                # ลบไฟล์ถ้าเกิดข้อผิดพลาด
                if os.path.exists(tmp_file.name):
                    os.unlink(tmp_file.name)
                return None
                
    except Exception as e:
        print(f"pyttsx3 error: {e}")
        return create_simple_beep_audio(text, model)

def create_simple_beep_audio(text: str, model: str = 'Default TTS Model') -> bytes:
    """
    สร้างเสียง beep แทนเสียงพูดถ้า TTS ไม่ทำงาน
    อย่างน้อยจะมีเสียงออกมา
    """
    import numpy as np
    
    # สร้างเสียง beep ตามจำนวนคำ
    words = text.split()
    sample_rate = 22050
    beep_duration = 0.3
    pause_duration = 0.2
    
    audio_segments = []
    
    for i, word in enumerate(words):
        # เสียง beep สำหรับแต่ละคำ (ปรับตามโมเดล)
        t = np.linspace(0, beep_duration, int(sample_rate * beep_duration))
        
        # ปรับความถี่ตามโมเดล
        base_freq = 800
        if 'Female' in model:
            base_freq = 1000  # เสียงแหลมกว่า
        elif 'Male' in model:
            base_freq = 600   # เสียงหนักกว่า
            
        frequency = base_freq + (i % 3) * 200  # ความถี่ต่างกันสำหรับแต่ละคำ
        beep = 0.3 * np.sin(2 * np.pi * frequency * t)
        
        # envelope สำหรับเสียง beep
        envelope = np.exp(-3 * t)
        beep *= envelope
        
        audio_segments.append(beep)
        
        # หยุดระหว่างคำ
        if i < len(words) - 1:
            pause = np.zeros(int(sample_rate * pause_duration))
            audio_segments.append(pause)
    
    # รวมเสียงทั้งหมด
    full_audio = np.concatenate(audio_segments) if audio_segments else np.zeros(sample_rate)
    
    # แปลงเป็น int16
    audio_int16 = (full_audio * 32767).astype(np.int16)
    
    # สร้าง WAV header
    wav_header = bytearray()
    wav_header.extend(b'RIFF')
    wav_header.extend((36 + len(audio_int16) * 2).to_bytes(4, 'little'))
    wav_header.extend(b'WAVE')
    wav_header.extend(b'fmt ')
    wav_header.extend((16).to_bytes(4, 'little'))
    wav_header.extend((1).to_bytes(2, 'little'))
    wav_header.extend((1).to_bytes(2, 'little'))
    wav_header.extend(sample_rate.to_bytes(4, 'little'))
    wav_header.extend((sample_rate * 2).to_bytes(4, 'little'))
    wav_header.extend((2).to_bytes(2, 'little'))
    wav_header.extend((16).to_bytes(2, 'little'))
    wav_header.extend(b'data')
    wav_header.extend((len(audio_int16) * 2).to_bytes(4, 'little'))
    
    return bytes(wav_header) + audio_int16.tobytes()

def convert_mp3_to_wav(mp3_data: bytes) -> bytes:
    """
    แปลง MP3 เป็น WAV สำหรับการเล่นใน Streamlit
    """
    try:
        from pydub import AudioSegment
        import io
        
        # โหลด MP3 จาก bytes
        audio = AudioSegment.from_mp3(io.BytesIO(mp3_data))
        
        # แปลงเป็น WAV
        wav_buffer = io.BytesIO()
        audio.export(wav_buffer, format="wav")
        wav_buffer.seek(0)
        
        return wav_buffer.getvalue()
        
    except Exception as e:
        print(f"MP3 to WAV conversion error: {e}")
        # ถ้าแปลงไม่ได้ ให้ return MP3 data ไปเลย
        return mp3_data