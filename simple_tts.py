"""
Simple Text-to-Speech Engine
ใช้หลักการ Formant Synthesis สำหรับสร้างเสียงพูดจากข้อความ
"""

import numpy as np
import io

class SimpleTTS:
    def __init__(self, sample_rate=22050):
        self.sample_rate = sample_rate
        
        # Thai phoneme mappings (แมปเสียงไทย)
        self.thai_vowels = {
            'a': (700, 1220),   # อา
            'i': (270, 2290),   # อี  
            'u': (300, 870),    # อู
            'e': (530, 1840),   # เอ
            'o': (570, 840),    # โอ
            'ə': (500, 1500),   # เออ (default)
        }
        
        # English phoneme mappings
        self.english_vowels = {
            'a': (730, 1090),   # cat
            'e': (530, 1840),   # bed  
            'i': (270, 2290),   # beat
            'o': (570, 840),    # boat
            'u': (300, 870),    # boot
        }
        
        # Consonant characteristics
        self.consonants = {
            'voiced': ['b', 'd', 'g', 'v', 'z', 'm', 'n', 'l', 'r'],
            'unvoiced': ['p', 't', 'k', 'f', 's', 'h'],
        }
    
    def char_to_phoneme(self, char):
        """แปลงตัวอักษรเป็นโฟนีม"""
        char = char.lower()
        
        # Thai vowels
        if char in 'าะ':
            return 'a', self.thai_vowels['a']
        elif char in 'ีิ':
            return 'i', self.thai_vowels['i']
        elif char in 'ูุ':
            return 'u', self.thai_vowels['u']
        elif char in 'เแ':
            return 'e', self.thai_vowels['e']
        elif char in 'โอ':
            return 'o', self.thai_vowels['o']
        
        # English vowels
        elif char in 'aeiou':
            vowel_map = {'a': 'a', 'e': 'e', 'i': 'i', 'o': 'o', 'u': 'u'}
            phoneme = vowel_map[char]
            return phoneme, self.english_vowels[phoneme]
        
        # Thai consonants - use default vowel
        elif char in 'กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ':
            return 'consonant', self.thai_vowels['ə']
        
        # English consonants
        elif char in 'bcdfghjklmnpqrstvwxyz':
            return 'consonant', self.english_vowels['e']
        
        # Default
        return 'silence', (0, 0)
    
    def generate_vowel(self, formants, duration, fundamental_freq=150.0):
        """สร้างเสียงสระด้วย Formant Synthesis"""
        t = np.linspace(0, duration, int(self.sample_rate * duration))
        
        f1, f2 = formants
        if f1 == 0 and f2 == 0:  # silence
            return np.zeros_like(t)
        
        # Generate fundamental frequency and formants
        signal = np.zeros_like(t)
        
        # Fundamental frequency (การสั่นของเส้นเสียง)
        signal += 0.5 * np.sin(2 * np.pi * fundamental_freq * t)
        
        # First formant (F1) - เสียงหลักของสระ
        signal += 0.3 * np.sin(2 * np.pi * f1 * t)
        
        # Second formant (F2) - เสียงประกอบ
        signal += 0.2 * np.sin(2 * np.pi * f2 * t)
        
        # Apply envelope (การเริ่มและจบเสียง)
        envelope = self.create_envelope(len(signal))
        signal *= envelope
        
        return signal
    
    def generate_consonant(self, formants, duration, consonant_type='voiced'):
        """สร้างเสียงพยัญชนะ"""
        t = np.linspace(0, duration, int(self.sample_rate * duration))
        
        f1, f2 = formants
        
        if consonant_type == 'voiced':
            # เสียงพยัญชนะที่มีเสียงหึ่ง (เช่น บ, ด, ก)
            fundamental = 120
            signal = 0.3 * np.sin(2 * np.pi * fundamental * t)
            signal += 0.2 * np.sin(2 * np.pi * f1 * t)
            # เพิ่มเสียงรบกวนเล็กน้อย
            signal += 0.1 * np.random.normal(0, 0.1, len(t))
        else:
            # เสียงพยัญชนะที่ไม่มีเสียงหึ่ง (เช่น ป, ต, ค)
            signal = 0.3 * np.random.normal(0, 0.2, len(t))
            # เพิ่มความถี่สูงสำหรับเสียง fricative
            signal += 0.1 * np.sin(2 * np.pi * f2 * t)
        
        # Apply envelope
        envelope = self.create_envelope(len(signal))
        signal *= envelope
        
        return signal
    
    def create_envelope(self, length):
        """สร้าง envelope สำหรับการเริ่มและจบเสียงอย่างนุ่มนวล"""
        envelope = np.ones(length)
        
        # Attack (10% ของความยาว)
        attack_len = length // 10
        envelope[:attack_len] = np.linspace(0, 1, attack_len)
        
        # Release (20% ของความยาว)
        release_len = length // 5
        envelope[-release_len:] = np.linspace(1, 0, release_len)
        
        return envelope
    
    def text_to_speech(self, text, speed=1.0, pitch=1.0):
        """แปลงข้อความเป็นเสียงพูด"""
        if not text.strip():
            return np.array([])
        
        # คำนวณระยะเวลาแต่ละเสียง
        phoneme_duration = 0.15 / speed  # ปกติ 150ms ต่อโฟนีม
        pause_duration = 0.05 / speed    # หยุดระหว่างคำ 50ms
        
        audio_segments = []
        words = text.split()
        
        for word_idx, word in enumerate(words):
            # เพิ่มหยุดระหว่างคำ
            if word_idx > 0:
                pause_samples = int(self.sample_rate * pause_duration)
                audio_segments.append(np.zeros(pause_samples))
            
            # สร้างเสียงสำหรับแต่ละตัวอักษร
            for char in word:
                if char.isalpha() or char in 'กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮเแโใไะาำิีึืุูู์':
                    phoneme_type, formants = self.char_to_phoneme(char)
                    
                    # ปรับ pitch
                    adjusted_formants = (formants[0] * pitch, formants[1] * pitch)
                    
                    if phoneme_type in ['a', 'i', 'u', 'e', 'o']:
                        # เสียงสระ
                        segment = self.generate_vowel(
                            adjusted_formants, 
                            phoneme_duration, 
                            fundamental_freq=150.0 * pitch
                        )
                    elif phoneme_type == 'consonant':
                        # เสียงพยัญชนะ
                        char_lower = char.lower()
                        consonant_type = 'voiced' if char_lower in self.consonants['voiced'] else 'unvoiced'
                        segment = self.generate_consonant(
                            adjusted_formants, 
                            phoneme_duration * 0.7,  # พยัญชนะสั้นกว่า
                            consonant_type
                        )
                    else:
                        # ความเงียบ
                        segment = np.zeros(int(self.sample_rate * phoneme_duration * 0.5))
                    
                    audio_segments.append(segment)
        
        # รวมเสียงทั้งหมด
        if audio_segments:
            full_audio = np.concatenate(audio_segments)
            
            # Normalize เสียง
            if np.max(np.abs(full_audio)) > 0:
                full_audio = full_audio / np.max(np.abs(full_audio)) * 0.8
            
            return full_audio
        else:
            return np.array([])
    
    def create_wav_bytes(self, audio_data):
        """สร้างไฟล์ WAV จากข้อมูลเสียง"""
        if len(audio_data) == 0:
            # สร้างเสียงเงียบสั้นๆ
            audio_data = np.zeros(self.sample_rate // 2)  # 0.5 วินาที
        
        # แปลงเป็น int16
        audio_int16 = (audio_data * 32767).astype(np.int16)
        
        # สร้าง WAV header
        wav_header = bytearray()
        wav_header.extend(b'RIFF')
        wav_header.extend((36 + len(audio_int16) * 2).to_bytes(4, 'little'))
        wav_header.extend(b'WAVE')
        wav_header.extend(b'fmt ')
        wav_header.extend((16).to_bytes(4, 'little'))
        wav_header.extend((1).to_bytes(2, 'little'))
        wav_header.extend((1).to_bytes(2, 'little'))
        wav_header.extend(self.sample_rate.to_bytes(4, 'little'))
        wav_header.extend((self.sample_rate * 2).to_bytes(4, 'little'))
        wav_header.extend((2).to_bytes(2, 'little'))
        wav_header.extend((16).to_bytes(2, 'little'))
        wav_header.extend(b'data')
        wav_header.extend((len(audio_int16) * 2).to_bytes(4, 'little'))
        
        return bytes(wav_header) + audio_int16.tobytes()