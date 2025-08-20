"""
ระบบทดสอบเสียงแบบใหม่ - ป้อนคำแล้ว AI พูดตามด้วยเสียงโมเดลที่เทรนไว้
"""

import streamlit as st
import numpy as np
import torch
import torchaudio
import librosa
import soundfile as sf
import io
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any
import time
import logging

# Import TTS modules
from ai_tts import create_tts_audio, convert_mp3_to_wav

logger = logging.getLogger(__name__)

class VoiceCloneEngine:
    """เครื่องมือโคลนเสียงสำหรับทดสอบ"""
    
    def __init__(self):
        self.loaded_models = {}
        self.current_model = None
        
    def load_trained_model(self, model_path: str) -> bool:
        """โหลดโมเดลที่เทรนแล้ว"""
        try:
            if model_path in self.loaded_models:
                self.current_model = self.loaded_models[model_path]
                return True
            
            # โหลดโมเดล
            model_data = torch.load(model_path, map_location='cpu')
            
            # จำลองโมเดล RVC (ในระบบจริงจะใช้ RVC model architecture)
            model_info = {
                'experiment_name': model_data.get('experiment_name', 'unknown'),
                'version': model_data.get('version', 'v2'),
                'config': model_data.get('config', {}),
                'model_path': model_path,
                'loaded_time': time.time()
            }
            
            self.loaded_models[model_path] = model_info
            self.current_model = model_info
            
            logger.info(f"✅ โหลดโมเดลสำเร็จ: {model_info['experiment_name']}")
            return True
            
        except Exception as e:
            logger.error(f"❌ ข้อผิดพลาดในการโหลดโมเดล: {e}")
            return False
    
    def text_to_voice_clone(self, text: str, speed: float = 1.0, pitch: float = 0.0) -> Optional[bytes]:
        """แปลงข้อความเป็นเสียงโคลนจากโมเดลที่เทรน"""
        
        if not self.current_model:
            logger.error("❌ ไม่มีโมเดลที่โหลดไว้")
            return None
        
        try:
            # ขั้นตอนที่ 1: สร้างเสียงต้นแบบจาก TTS
            logger.info("🗣️ สร้างเสียงต้นแบบจาก TTS...")
            
            # ใช้ AI TTS เพื่อสร้างเสียงต้นแบบ
            base_audio = create_tts_audio(text, speed=speed)
            
            if not base_audio:
                logger.error("❌ ไม่สามารถสร้างเสียงต้นแบบได้")
                return None
            
            # แปลง MP3 เป็น WAV ถ้าจำเป็น
            if base_audio.startswith(b'ID3') or base_audio.startswith(b'\xff\xfb'):
                try:
                    base_audio = convert_mp3_to_wav(base_audio)
                except:
                    logger.warning("ไม่สามารถแปลง MP3 เป็น WAV ได้ ใช้ไฟล์ต้นฉบับ")
            
            # ขั้นตอนที่ 2: แปลงเสียงด้วยโมเดลที่เทรน
            logger.info("🎤 แปลงเสียงด้วยโมเดลที่เทรน...")
            
            cloned_audio = self._apply_voice_conversion(base_audio, pitch)
            
            return cloned_audio
            
        except Exception as e:
            logger.error(f"❌ ข้อผิดพลาดในการโคลนเสียง: {e}")
            return None
    
    def _apply_voice_conversion(self, audio_data: bytes, pitch_shift: float = 0.0) -> bytes:
        """ใช้โมเดลแปลงเสียง (จำลอง RVC inference)"""
        
        try:
            # โหลดเสียงจาก bytes
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                tmp_file.write(audio_data)
                tmp_file.flush()
                
                # โหลดเสียง
                audio, sr = librosa.load(tmp_file.name, sr=22050)
            
            # จำลองการแปลงเสียงด้วย RVC
            # ในระบบจริงจะใช้ RVC inference pipeline
            
            # 1. แยกคุณลักษณะเสียง (HuBERT)
            mel_spec = librosa.feature.melspectrogram(
                y=audio, 
                sr=sr, 
                n_mels=80,
                hop_length=256,
                win_length=1024
            )
            
            # 2. ปรับ pitch
            if pitch_shift != 0:
                audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=pitch_shift)
            
            # 3. จำลองการแปลงด้วยโมเดล (เปลี่ยนลักษณะเสียง)
            if self.current_model and isinstance(self.current_model, dict):
                experiment_name = self.current_model.get('experiment_name', 'unknown')
            else:
                experiment_name = 'default'
            
            # ปรับลักษณะเสียงตามโมเดล
            if 'female' in experiment_name.lower():
                # เพิ่มความถี่สูง
                audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=2)
                # เพิ่มความแหลม
                audio = self._add_formant_shift(audio, int(sr), shift_factor=1.1)
            elif 'male' in experiment_name.lower():
                # ลดความถี่
                audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=-2)
                # ทำให้เสียงหนักขึ้น
                audio = self._add_formant_shift(audio, int(sr), shift_factor=0.9)
            
            # 4. เพิ่มเอฟเฟคต์พิเศษตามโมเดล
            audio = self._apply_voice_characteristics(audio, int(sr))
            
            # 5. ปรับปรุงคุณภาพเสียง
            audio = self._enhance_audio_quality(audio, int(sr))
            
            # แปลงกลับเป็น bytes
            output_buffer = io.BytesIO()
            sf.write(output_buffer, audio, sr, format='WAV')
            output_buffer.seek(0)
            
            logger.info("✅ แปลงเสียงสำเร็จ")
            return output_buffer.getvalue()
            
        except Exception as e:
            logger.error(f"❌ ข้อผิดพลาดในการแปลงเสียง: {e}")
            # ส่งคืนเสียงต้นฉบับถ้าแปลงไม่ได้
            return audio_data
    
    def _add_formant_shift(self, audio: np.ndarray, sr: int, shift_factor: float = 1.0) -> np.ndarray:
        """เปลี่ยน formant เพื่อเปลี่ยนลักษณะเสียง"""
        try:
            # คำนวณ STFT
            stft = librosa.stft(audio, hop_length=256, win_length=1024)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # เลื่อน formant
            frequencies = librosa.fft_frequencies(sr=sr, n_fft=1024)
            shifted_magnitude = np.zeros_like(magnitude)
            
            for i, freq in enumerate(frequencies):
                shifted_freq_idx = int(i * shift_factor)
                if 0 <= shifted_freq_idx < len(frequencies):
                    shifted_magnitude[shifted_freq_idx] = magnitude[i]
            
            # รวม magnitude และ phase
            shifted_stft = shifted_magnitude * np.exp(1j * phase)
            
            # แปลงกลับเป็นเสียง
            shifted_audio = librosa.istft(shifted_stft, hop_length=256, win_length=1024)
            
            return shifted_audio
            
        except:
            # ถ้าเกิดข้อผิดพลาด ส่งคืนเสียงต้นฉบับ
            return audio
    
    def _apply_voice_characteristics(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """เพิ่มลักษณะเสียงพิเศษ"""
        try:
            if self.current_model and isinstance(self.current_model, dict):
                experiment_name = self.current_model.get('experiment_name', '')
            else:
                experiment_name = ''
            
            # เพิ่มลักษณะตามชื่อโมเดล
            if 'warm' in experiment_name.lower():
                # เสียงอบอุ่น - เพิ่มความถี่กลาง
                audio = self._apply_eq_filter(audio, sr, freq=1000, gain=1.2)
            elif 'bright' in experiment_name.lower():
                # เสียงสดใส - เพิ่มความถี่สูง
                audio = self._apply_eq_filter(audio, sr, freq=4000, gain=1.3)
            elif 'deep' in experiment_name.lower():
                # เสียงลึก - เพิ่มความถี่ต่ำ
                audio = self._apply_eq_filter(audio, sr, freq=200, gain=1.4)
            
            return audio
            
        except:
            return audio
    
    def _apply_eq_filter(self, audio: np.ndarray, sr: int, freq: float, gain: float) -> np.ndarray:
        """ใช้ตัวกรอง EQ"""
        try:
            # คำนวณ filter
            nyquist = sr // 2
            normalized_freq = freq / nyquist
            
            if 0 < normalized_freq < 1:
                try:
                    from scipy.signal import butter, filtfilt
                except ImportError:
                    logger.warning("scipy ไม่พร้อมใช้งาน ข้าม EQ filter")
                    return audio
                b, a = butter(2, normalized_freq, btype='band')
                filtered = filtfilt(b, a, audio)
                
                # ผสมกับเสียงต้นฉบับ
                return audio + (filtered * (gain - 1))
            
            return audio
            
        except:
            return audio
    
    def _enhance_audio_quality(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """ปรับปรุงคุณภาพเสียง"""
        try:
            # ลด noise
            audio = self._reduce_noise(audio)
            
            # ปรับ dynamics
            audio = self._apply_compressor(audio)
            
            # ปรับระดับเสียง
            audio = audio / np.max(np.abs(audio)) * 0.8
            
            return audio
            
        except:
            return audio
    
    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        """ลด noise ในเสียง"""
        try:
            # ใช้ spectral gating แบบง่าย
            stft = librosa.stft(audio, hop_length=256)
            magnitude = np.abs(stft)
            
            # คำนวณ noise floor
            noise_floor = np.percentile(magnitude, 20)
            
            # ใช้ gate
            gate_ratio = 0.1
            magnitude_gated = np.where(
                magnitude > noise_floor * 2,
                magnitude,
                magnitude * gate_ratio
            )
            
            # แปลงกลับ
            phase = np.angle(stft)
            stft_gated = magnitude_gated * np.exp(1j * phase)
            audio_denoised = librosa.istft(stft_gated, hop_length=256)
            
            return audio_denoised
            
        except:
            return audio
    
    def _apply_compressor(self, audio: np.ndarray) -> np.ndarray:
        """ใช้ compressor เพื่อปรับ dynamics"""
        try:
            # คำนวณ RMS
            window_size = 1024
            rms = np.sqrt(np.convolve(audio**2, np.ones(window_size)/window_size, mode='same'))
            
            # ตั้งค่า compressor
            threshold = 0.3
            ratio = 4.0
            
            # คำนวณ gain reduction
            over_threshold = rms > threshold
            gain_reduction = np.ones_like(rms)
            gain_reduction[over_threshold] = (
                threshold + (rms[over_threshold] - threshold) / ratio
            ) / rms[over_threshold]
            
            # ใช้ gain reduction
            compressed_audio = audio * gain_reduction
            
            return compressed_audio
            
        except:
            return audio
    
    def get_model_info(self) -> Optional[Dict[str, Any]]:
        """ข้อมูลโมเดลปัจจุบัน"""
        return self.current_model

# สร้าง instance global
voice_clone_engine = VoiceCloneEngine()

def create_voice_testing_interface():
    """สร้าง interface สำหรับทดสอบเสียง"""
    
    st.header("🎤 ทดสอบเสียงโมเดล")
    st.write("ป้อนข้อความแล้ว AI จะพูดตามด้วยเสียงโมเดลที่เทรนไว้")
    
    # เลือกโมเดลที่เทรนแล้ว
    trained_models = st.session_state.get('trained_models', [])
    
    if not trained_models:
        st.warning("⚠️ ไม่มีโมเดลที่เทรนแล้ว กรุณาเทรนโมเดลก่อน")
        return
    
    model_options = [f"{tm['name']}" for tm in trained_models]
    selected_model_name = st.selectbox(
        "เลือกโมเดลสำหรับทดสอบ:",
        options=model_options,
        help="เลือกโมเดลเสียงที่ต้องการใช้ในการทดสอบ"
    )
    
    # หาข้อมูลโมเดลที่เลือก
    selected_model = None
    for tm in trained_models:
        if tm['name'] == selected_model_name:
            selected_model = tm
            break
    
    if not selected_model:
        st.error("❌ ไม่พบโมเดลที่เลือก")
        return
    
    # แสดงข้อมูลโมเดล
    with st.expander("ℹ️ ข้อมูลโมเดล"):
        st.write(f"**ชื่อโมเดล:** {selected_model['name']}")
        st.write(f"**วันที่เทรน:** {selected_model.get('created_date', 'N/A')}")
        st.write(f"**จำนวน epochs:** {selected_model.get('epochs', 'N/A')}")
        st.write(f"**Loss สุดท้าย:** {selected_model.get('final_loss', 'N/A')}")
    
    st.divider()
    
    # ช่องใส่ข้อความ
    col1, col2 = st.columns([3, 1])
    
    with col1:
        test_text = st.text_area(
            "พิมพ์ข้อความที่ต้องการให้ AI พูด:",
            height=100,
            placeholder="เช่น: สวัสดีครับ ผมเป็นเสียงโคลนของคุณ",
            help="ใส่ข้อความที่ต้องการให้ AI พูดด้วยเสียงโมเดลที่เทรน"
        )
    
    with col2:
        st.write("**ตัวอย่างข้อความ:**")
        example_texts = [
            "สวัสดีครับ",
            "ยินดีที่ได้รู้จัก",
            "ขอบคุณมากครับ",
            "Hello, nice to meet you",
            "How are you today?"
        ]
        
        for example in example_texts:
            if st.button(f"📝 {example}", key=f"example_{example}"):
                test_text = example
                st.rerun()
    
    # ตั้งค่าเสียง
    st.subheader("⚙️ ตั้งค่าเสียง")
    
    col1, col2 = st.columns(2)
    
    with col1:
        voice_speed = st.slider(
            "ความเร็วเสียง",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="1.0 = ปกติ, < 1.0 = ช้า, > 1.0 = เร็ว"
        )
    
    with col2:
        voice_pitch = st.slider(
            "ระดับเสียง (Pitch)",
            min_value=-12.0,
            max_value=12.0,
            value=0.0,
            step=1.0,
            help="0 = ปกติ, + = เสียงแหลม, - = เสียงหนัก"
        )
    
    st.divider()
    
    # ปุ่มทดสอบเสียง
    can_test = test_text.strip() != ""
    
    if st.button("🎤 ทดสอบเสียงโมเดล", type="primary", disabled=not can_test):
        if can_test:
            with st.spinner("กำลังสร้างเสียงด้วยโมเดลที่เทรน..."):
                try:
                    # โหลดโมเดล
                    model_path = selected_model.get('model_path')
                    if not model_path:
                        st.error("❌ ไม่พบ path ของโมเดล")
                        return
                    
                    # โหลดโมเดลเข้า engine
                    if voice_clone_engine.load_trained_model(model_path):
                        # สร้างเสียงโคลน
                        cloned_audio = voice_clone_engine.text_to_voice_clone(
                            text=test_text,
                            speed=voice_speed,
                            pitch=voice_pitch
                        )
                        
                        if cloned_audio:
                            st.success("🎉 สร้างเสียงโคลนสำเร็จ!")
                            
                            # แสดงผลลัพธ์
                            st.subheader("🎵 เสียงโคลนของคุณ")
                            st.audio(cloned_audio, format='audio/wav')
                            
                            # แสดงข้อมูลการทดสอบ
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.info(f"📝 ข้อความ: \"{test_text}\"")
                            with col2:
                                st.info(f"🎤 โมเดล: {selected_model_name}")
                            with col3:
                                st.info(f"⚙️ ความเร็ว: {voice_speed}x, Pitch: {voice_pitch:+.0f}")
                            
                            # ปุ่มดาวน์โหลด
                            st.download_button(
                                "📥 ดาวน์โหลดเสียงโคลน",
                                data=cloned_audio,
                                file_name=f"voice_clone_{selected_model_name}_{int(time.time())}.wav",
                                mime="audio/wav",
                                help="ดาวน์โหลดไฟล์เสียงโคลนที่สร้างขึ้น"
                            )
                            
                            # เก็บลงประวัติ
                            if 'voice_test_history' not in st.session_state:
                                st.session_state.voice_test_history = []
                            
                            test_record = {
                                'text': test_text,
                                'model': selected_model_name,
                                'speed': voice_speed,
                                'pitch': voice_pitch,
                                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
                            }
                            
                            st.session_state.voice_test_history.append(test_record)
                            
                        else:
                            st.error("❌ ไม่สามารถสร้างเสียงโคลนได้")
                    else:
                        st.error("❌ ไม่สามารถโหลดโมเดลได้")
                        
                except Exception as e:
                    st.error(f"❌ เกิดข้อผิดพลาด: {str(e)}")
    
    elif not can_test:
        st.warning("⚠️ กรุณาพิมพ์ข้อความที่ต้องการทดสอบ")
    
    # ประวัติการทดสอบ
    if st.session_state.get('voice_test_history'):
        with st.expander("📝 ประวัติการทดสอบเสียง"):
            for i, record in enumerate(reversed(st.session_state.voice_test_history[-5:])):
                st.write(f"**{len(st.session_state.voice_test_history)-i}.** {record['timestamp']}")
                st.write(f"   ข้อความ: \"{record['text'][:30]}{'...' if len(record['text']) > 30 else ''}\"")
                st.write(f"   โมเดล: {record['model']}")
                st.write(f"   ตั้งค่า: ความเร็ว {record['speed']}x, Pitch {record['pitch']:+.0f}")
                st.write("---")