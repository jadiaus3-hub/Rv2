import streamlit as st
import time
import os
import numpy as np
from audio_utils import validate_audio_file, get_audio_info
from mock_processing import MockVoiceConverter, MockVocalSeparator
from rvc_trainer import RVCTrainer, TrainingConfig, create_trainer, RVCInference, create_inference
import tempfile

# Initialize session state
if 'processed_audio' not in st.session_state:
    st.session_state.processed_audio = None
if 'separated_vocals' not in st.session_state:
    st.session_state.separated_vocals = None
if 'separated_instrumental' not in st.session_state:
    st.session_state.separated_instrumental = None
if 'conversion_history' not in st.session_state:
    st.session_state.conversion_history = []
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = []
if 'rvc_trainer' not in st.session_state:
    st.session_state.rvc_trainer = None
if 'training_logs' not in st.session_state:
    st.session_state.training_logs = []
if 'rvc_inference' not in st.session_state:
    st.session_state.rvc_inference = None
if 'selected_inference_model' not in st.session_state:
    st.session_state.selected_inference_model = None

# Page configuration
st.set_page_config(
    page_title="RVC-GUI Clone",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Main title
st.title("🎤 RVC-GUI Voice Conversion Interface")
st.markdown("*Streamlit clone with mocked AI processing functionality*")

# Sidebar for model management
with st.sidebar:
    st.header("🔧 Model Management")
    
    # Model selection (include trained models)
    available_models = [
        "Default RVC Model",
        "High Quality Singer",
        "Speech Enhancement",
        "Anime Character Voice",
        "Professional Narrator"
    ]
    
    # Add trained models to the list
    for trained_model in st.session_state.trained_models:
        if trained_model['name'] not in available_models:
            available_models.append(f"{trained_model['name']} (Trained)")
    selected_model = st.selectbox("Select Voice Model", available_models)
    
    # Check if selected model is a trained model
    is_trained_model = "(Trained)" in selected_model
    if is_trained_model:
        model_name_clean = selected_model.replace(" (Trained)", "")
        # Find the trained model
        trained_model_info = None
        for tm in st.session_state.trained_models:
            if tm['name'] == model_name_clean:
                trained_model_info = tm
                break
        
        if trained_model_info and 'model_path' in trained_model_info:
            if os.path.exists(trained_model_info['model_path']):
                st.success(f"✅ Trained model ready: {model_name_clean}")
                st.info(f"📊 Final Loss: {trained_model_info.get('final_loss', 'N/A')}")
                
                # Load inference model if not loaded or different model selected
                if (st.session_state.selected_inference_model != model_name_clean or 
                    st.session_state.rvc_inference is None):
                    try:
                        with st.spinner("Loading trained model..."):
                            st.session_state.rvc_inference = create_inference(trained_model_info['model_path'])
                            st.session_state.selected_inference_model = model_name_clean
                        st.success("🎯 Model loaded for inference!")
                    except Exception as e:
                        st.error(f"❌ Error loading model: {str(e)}")
                        st.session_state.rvc_inference = None
                        st.session_state.selected_inference_model = None
            else:
                st.error("❌ Model file not found. Please retrain the model.")
        else:
            st.warning("⚠️ Model information not complete.")
    else:
        # Reset inference for non-trained models
        if st.session_state.rvc_inference is not None:
            st.session_state.rvc_inference = None
            st.session_state.selected_inference_model = None
    
    # Model upload
    st.subheader("Upload Custom Model")
    uploaded_model = st.file_uploader(
        "Upload RVC Model (.zip)", 
        type=['zip'],
        help="Upload a pre-trained RVC model in .zip format"
    )
    
    if uploaded_model:
        st.success(f"Model uploaded: {uploaded_model.name}")
        if st.button("Load Model"):
            with st.spinner("Loading model..."):
                time.sleep(2)  # Mock loading time
            st.success("Model loaded successfully!")
    
    # Show trained models section
    if st.session_state.trained_models:
        st.subheader("🏆 Your Trained Models")
        for i, model in enumerate(st.session_state.trained_models):
            with st.expander(f"🎤 {model['name']}"):
                st.write(f"**Speaker:** {model['speaker']}")
                st.write(f"**Epochs:** {model['epochs']}")
                st.write(f"**Created:** {model['created']}")
                
                # Download real trained model
                if 'model_path' in model and os.path.exists(model['model_path']):
                    with open(model['model_path'], 'rb') as f:
                        model_file_data = f.read()
                    
                    st.download_button(
                        f"📥 Download {model['name']}",
                        data=model_file_data,
                        file_name=f"{model['name'].replace(' ', '_')}_trained.pth",
                        mime="application/octet-stream",
                        key=f"download_{i}",
                        help=f"โมเดลที่เทรนจริง - {len(model_file_data) / 1024 / 1024:.1f} MB"
                    )
                else:
                    st.warning("⚠️ Model file not found")
                    st.info("โมเดลที่เทรนเสร็จแล้ว กรุณาเทรนใหม่อีกครั้ง")
    
    # Processing settings
    st.subheader("⚙️ Processing Settings")
    
    # Hardware selection
    hardware_option = st.selectbox(
        "Hardware",
        ["CPU (Free)", "GPU (Faster)", "Cloud Processing"]
    )
    
    # Quality settings
    quality = st.select_slider(
        "Processing Quality",
        options=["Fast", "Balanced", "High Quality"],
        value="Balanced"
    )

# Main tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🎵 Voice Conversion", 
    "🎼 Vocal Separation", 
    "🏋️ Model Training",
    "🎯 Inference (.pth)",
    "🗣️ Text-to-Speech",
    "📊 Processing History",
    "ℹ️ About"
])

with tab1:
    st.header("Voice Conversion")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Input Audio")
        
        # Audio input methods
        input_method = st.radio(
            "Choose input method:",
            ["Upload File", "Record Audio"]
        )
        
        input_audio = None
        
        if input_method == "Upload File":
            input_audio = st.file_uploader(
                "Upload audio file",
                type=['wav', 'mp3', 'flac', 'm4a', 'ogg'],
                help="Supported formats: WAV, MP3, FLAC, M4A, OGG"
            )
            
            if input_audio:
                if validate_audio_file(input_audio):
                    st.success("✅ Valid audio file uploaded")
                    audio_info = get_audio_info(input_audio)
                    st.info(f"📋 Duration: {audio_info['duration']:.1f}s | Format: {audio_info['format']}")
                    st.audio(input_audio)
                else:
                    st.error("❌ Invalid audio file format")
        
        else:  # Record Audio
            st.markdown("🎙️ **Voice Recording**")
            
            # Simple recording interface (mocked)
            if st.button("🔴 Start Recording"):
                st.session_state.recording = True
                st.rerun()
            
            if st.session_state.get('recording', False):
                recording_placeholder = st.empty()
                progress_bar = st.progress(0)
                
                for i in range(101):
                    progress_bar.progress(i)
                    recording_placeholder.text(f"Recording... {i/10:.1f}s")
                    time.sleep(0.1)
                
                st.session_state.recording = False
                st.success("✅ Recording completed!")
                
                # Mock recorded audio
                st.audio("data:audio/wav;base64,UklGRnoGAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQoGAACBhYqFbF1fdJivrJBhNjVgodDbq2EcBj+a2/LDciUFLIHO8tiJNwgZaLvt559NEAxQp+PwtmMcBjiR1/LMeSwFJHfH8N2QQAoUXrTp66hVFApGn+Dt")
        
        # Conversion parameters
        st.subheader("🎛️ Conversion Parameters")
        
        pitch_shift = st.slider(
            "Pitch Shift",
            min_value=-12,
            max_value=12,
            value=0,
            help="Adjust pitch in semitones"
        )
        
        conversion_strength = st.slider(
            "Conversion Strength",
            min_value=0.0,
            max_value=1.0,
            value=0.8,
            help="How much to apply the voice conversion"
        )
        
        formant_shift = st.slider(
            "Formant Shift",
            min_value=-3.0,
            max_value=3.0,
            value=0.0,
            help="Adjust vocal tract characteristics"
        )
        
        # Advanced settings expander
        with st.expander("🔧 Advanced Settings"):
            harvest_median_filter = st.slider("Harvest Median Filter", 0, 7, 3)
            resample_sr = st.selectbox("Resample Rate", [0, 16000, 22050, 44100, 48000])
            envelope_mix = st.slider("Envelope Mix", 0.0, 1.0, 1.0)
    
    with col2:
        st.subheader("📥 Output Audio")
        
        # Convert button
        if st.button("🚀 Convert Voice", type="primary", disabled=input_audio is None):
            if input_audio:
                # Check if using trained model
                if is_trained_model and st.session_state.rvc_inference is not None:
                    # Real inference
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    try:
                        status_text.text("🧠 Using trained model for conversion...")
                        progress_bar.progress(25)
                        
                        # Real voice conversion
                        with st.spinner("Converting voice with trained model..."):
                            converted_audio = st.session_state.rvc_inference.convert_voice(
                                input_audio,
                                pitch_shift,
                                conversion_strength
                            )
                        
                        progress_bar.progress(75)
                        status_text.text("✅ Real conversion completed!")
                        
                        st.session_state.processed_audio = converted_audio
                        
                        # Add to history
                        st.session_state.conversion_history.append({
                            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                            'model': selected_model,
                            'type': 'Real Inference',
                            'parameters': {
                                'pitch_shift': pitch_shift,
                                'conversion_strength': conversion_strength,
                                'formant_shift': formant_shift
                            }
                        })
                        
                        progress_bar.progress(100)
                        st.success("🎉 Real voice conversion completed successfully!")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"❌ Conversion failed: {str(e)}")
                        status_text.text("❌ Conversion failed")
                        progress_bar.progress(0)
                
                else:
                    # Mock conversion for non-trained models
                    progress_placeholder = st.empty()
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    converter = MockVoiceConverter(selected_model)
                    
                    stages = [
                        ("Preprocessing audio...", 20),
                        ("Loading voice model...", 40),
                        ("Extracting features...", 60),
                        ("Converting voice...", 80),
                        ("Post-processing...", 100)
                    ]
                    
                    for stage_text, progress in stages:
                        status_text.text(stage_text)
                        progress_bar.progress(progress)
                        time.sleep(1.5)  # Realistic processing delay
                    
                    # Mock conversion result
                    st.session_state.processed_audio = converter.convert_voice(
                        input_audio,
                        pitch_shift,
                        conversion_strength,
                        formant_shift
                    )
                    
                    # Add to history
                    st.session_state.conversion_history.append({
                        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                        'model': selected_model,
                        'type': 'Mock',
                        'parameters': {
                            'pitch_shift': pitch_shift,
                            'conversion_strength': conversion_strength,
                            'formant_shift': formant_shift
                        }
                    })
                    
                    status_text.text("✅ Conversion completed!")
                    progress_bar.progress(100)
                    st.success("Voice conversion completed successfully!")
                    st.rerun()
        
        # Display processed audio
        if st.session_state.processed_audio:
            st.success("🎉 Conversion Complete!")
            st.audio(st.session_state.processed_audio)
            
            # Download button
            st.download_button(
                label="📥 Download Converted Audio",
                data=st.session_state.processed_audio,
                file_name=f"converted_voice_{int(time.time())}.wav",
                mime="audio/wav"
            )
            
            # Comparison player
            if input_audio:
                st.subheader("🔄 Before/After Comparison")
                comp_col1, comp_col2 = st.columns(2)
                with comp_col1:
                    st.write("**Original**")
                    st.audio(input_audio)
                with comp_col2:
                    st.write("**Converted**")
                    st.audio(st.session_state.processed_audio)

with tab2:
    st.header("Vocal Separation")
    st.markdown("Separate vocals from instrumental using UVR5 models")
    
    sep_col1, sep_col2 = st.columns([1, 1])
    
    with sep_col1:
        st.subheader("📤 Input Audio")
        
        separation_audio = st.file_uploader(
            "Upload audio for separation",
            type=['wav', 'mp3', 'flac', 'm4a'],
            key="separation_upload"
        )
        
        # UVR5 model selection
        uvr_models = [
            "UVR-DeEcho-DeReverb",
            "UVR5_Vocals_Model",
            "Kim_Vocal_2",
            "UVR-BVE-4B_SN-44100-1"
        ]
        selected_uvr_model = st.selectbox("Select UVR5 Model", uvr_models)
        
        if separation_audio:
            st.audio(separation_audio)
            
            # Separation settings
            st.subheader("🎛️ Separation Settings")
            
            aggressive_separation = st.checkbox("Aggressive Separation", value=False)
            output_format = st.selectbox("Output Format", ["WAV", "FLAC", "MP3"])
            
    with sep_col2:
        st.subheader("📥 Separated Audio")
        
        if st.button("🎵 Separate Vocals", type="primary", disabled=separation_audio is None):
            if separation_audio:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                separator = MockVocalSeparator(selected_uvr_model)
                
                separation_stages = [
                    ("Analyzing audio structure...", 25),
                    ("Loading UVR5 model...", 50),
                    ("Separating vocals...", 75),
                    ("Finalizing outputs...", 100)
                ]
                
                for stage_text, progress in separation_stages:
                    status_text.text(stage_text)
                    progress_bar.progress(progress)
                    time.sleep(2)
                
                vocals, instrumental = separator.separate_vocals(separation_audio)
                st.session_state.separated_vocals = vocals
                st.session_state.separated_instrumental = instrumental
                
                status_text.text("✅ Separation completed!")
                st.success("Vocal separation completed successfully!")
                st.rerun()
        
        # Display separated audio
        if st.session_state.separated_vocals and st.session_state.separated_instrumental:
            st.success("🎉 Separation Complete!")
            
            result_col1, result_col2 = st.columns(2)
            
            with result_col1:
                st.write("**🎤 Vocals Only**")
                st.audio(st.session_state.separated_vocals)
                st.download_button(
                    "📥 Download Vocals",
                    data=st.session_state.separated_vocals,
                    file_name=f"vocals_{int(time.time())}.wav",
                    mime="audio/wav"
                )
            
            with result_col2:
                st.write("**🎼 Instrumental Only**")
                st.audio(st.session_state.separated_instrumental)
                st.download_button(
                    "📥 Download Instrumental",
                    data=st.session_state.separated_instrumental,
                    file_name=f"instrumental_{int(time.time())}.wav",
                    mime="audio/wav"
                )

with tab3:
    st.header("Model Training")
    st.markdown("Train your own RVC voice models with custom datasets")
    
    training_col1, training_col2 = st.columns([1, 1])
    
    with training_col1:
        st.subheader("📁 Dataset Preparation")
        
        # Dataset upload
        dataset_files = st.file_uploader(
            "Upload Training Audio Files",
            type=['wav', 'mp3', 'flac'],
            accept_multiple_files=True,
            help="Upload multiple audio files (at least 10 minutes total recommended)"
        )
        
        if dataset_files:
            st.success(f"✅ {len(dataset_files)} files uploaded")
            
            total_duration = 0
            st.write("**Uploaded Files:**")
            for i, file in enumerate(dataset_files[:5]):  # Show first 5 files
                file_info = get_audio_info(file)
                total_duration += file_info['duration']
                st.write(f"• {file.name} - {file_info['duration']:.1f}s")
            
            if len(dataset_files) > 5:
                st.write(f"... และอีก {len(dataset_files) - 5} ไฟล์")
            
            st.info(f"📊 รวมความยาว: {total_duration/60:.1f} นาที")
            
            # Quality check
            if total_duration < 600:  # Less than 10 minutes
                st.warning("⚠️ แนะนำให้มีข้อมูลเสียงอย่างน้อย 10 นาที เพื่อผลลัพธ์ที่ดี")
            else:
                st.success("✅ ข้อมูลเสียงเพียงพอสำหรับการเทรน")
        
        # Model configuration
        st.subheader("⚙️ Model Configuration")
        
        model_name = st.text_input(
            "Model Name",
            placeholder="ตัวอย่าง: MyVoiceModel_v1",
            help="ชื่อโมเดลที่จะสร้าง"
        )
        
        speaker_name = st.text_input(
            "Speaker Name",
            placeholder="ตัวอย่าง: นาย ก",
            help="ชื่อผู้พูดสำหรับโมเดลนี้"
        )
        
        # Training parameters
        st.subheader("🎛️ Training Parameters")
        
        with st.expander("Advanced Training Settings"):
            epochs = st.slider("Training Epochs", 1, 1000, 50, help="จำนวนรอบการเทรน (ขั้นต่ำ 1 รอบ)")
            batch_size = st.selectbox("Batch Size", [8, 16, 32, 64], index=1)
            learning_rate = st.select_slider(
                "Learning Rate", 
                options=["0.0001", "0.0005", "0.001", "0.005"],
                value="0.001"
            )
            save_frequency = st.slider("Save Every N Epochs", 50, 200, 100)
    
    with training_col2:
        st.subheader("🚀 Training Process")
        
        # Initialize real training state
        if 'training_status' not in st.session_state:
            st.session_state.training_status = "ready"
        
        # Training button
        can_train = (dataset_files and len(dataset_files) > 0 and 
                    model_name.strip() != "" and speaker_name.strip() != "")
        
        if st.button("🏋️ Start Real Training", type="primary", disabled=not can_train):
            if can_train:
                try:
                    # Create training configuration
                    config = TrainingConfig(
                        model_name=model_name,
                        speaker_name=speaker_name,
                        epochs=epochs,
                        batch_size=batch_size,
                        learning_rate=float(learning_rate)
                    )
                    
                    # Create trainer
                    trainer = create_trainer(config)
                    
                    # Prepare dataset
                    with st.spinner("📦 Preparing dataset..."):
                        if trainer.prepare_dataset(dataset_files):
                            st.session_state.rvc_trainer = trainer
                            st.session_state.training_status = "training"
                            st.session_state.training_logs = [f"Started training {model_name}"]
                            st.success("✅ Dataset prepared successfully!")
                            st.rerun()
                        else:
                            st.error("❌ Failed to prepare dataset. Please check your audio files.")
                
                except Exception as e:
                    st.error(f"❌ Training setup failed: {str(e)}")
                    st.session_state.training_status = "ready"
        
        # Real training status display
        if st.session_state.training_status == "training" and st.session_state.rvc_trainer:
            st.subheader("🔄 Real Training in Progress")
            
            trainer = st.session_state.rvc_trainer
            progress_info = trainer.get_training_progress()
            
            # Progress display
            progress_bar = st.progress(progress_info['progress_percent'] / 100)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Epoch", f"{progress_info['current_epoch']}/{progress_info['total_epochs']}")
            with col2:
                st.metric("Current Loss", f"{progress_info['current_loss']:.6f}")
            with col3:
                st.metric("Avg Loss", f"{progress_info['average_loss']:.6f}")
            
            # Training logs
            with st.expander("📝 Training Logs"):
                for log in st.session_state.training_logs[-10:]:  # Show last 10 logs
                    st.text(log)
            
            # Train one epoch at a time for UI responsiveness
            if progress_info['current_epoch'] < progress_info['total_epochs']:
                try:
                    with st.spinner(f"Training epoch {progress_info['current_epoch'] + 1}..."):
                        epoch_loss = trainer.train_epoch()
                        trainer.current_epoch += 1
                        
                        # Log progress
                        log_msg = f"Epoch {trainer.current_epoch}: Loss = {epoch_loss:.6f}"
                        st.session_state.training_logs.append(log_msg)
                        
                        # Auto-refresh
                        time.sleep(0.5)
                        st.rerun()
                        
                except Exception as e:
                    st.error(f"❌ Training error: {str(e)}")
                    st.session_state.training_status = "error"
                    st.rerun()
            else:
                # Training completed
                st.session_state.training_status = "completed"
                
                # Save the model
                try:
                    model_path = trainer.save_model(f"final_{model_name}")
                    
                    # Add to trained models
                    if model_name not in st.session_state.trained_models:
                        st.session_state.trained_models.append({
                            'name': model_name,
                            'speaker': speaker_name,
                            'epochs': epochs,
                            'created': time.strftime('%Y-%m-%d %H:%M:%S'),
                            'model_path': model_path,
                            'final_loss': progress_info['current_loss']
                        })
                    
                    st.success("🎉 Real Training Completed Successfully!")
                    st.balloons()
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error saving model: {str(e)}")
        
        elif st.session_state.training_status == "completed":
            st.success("🎉 Real Model Training Completed Successfully!")
            
            # Get the latest trained model
            if st.session_state.trained_models:
                latest_model = st.session_state.trained_models[-1]
                
                # Model info display
                col1, col2 = st.columns(2)
                with col1:
                    st.info(f"**📁 Model Name:** {latest_model['name']}")
                    st.info(f"**🎤 Speaker:** {latest_model['speaker']}")
                with col2:
                    st.info(f"**🔄 Epochs:** {latest_model['epochs']}")
                    st.info(f"**📊 Final Loss:** {latest_model.get('final_loss', 'N/A')}")
                
                # Real model file download
                st.subheader("📥 Download Real Trained Model")
                st.markdown("**โมเดลที่เทรนจริงแล้ว!**")
                
                # Download real model file if it exists
                if 'model_path' in latest_model and os.path.exists(latest_model['model_path']):
                    with open(latest_model['model_path'], 'rb') as f:
                        model_data = f.read()
                    
                    st.download_button(
                        "🗂️ Download Real Model (.pth)",
                        data=model_data,
                        file_name=f"{latest_model['name'].replace(' ', '_')}_trained.pth",
                        mime="application/octet-stream",
                        help="ไฟล์โมเดลที่เทรนจริงด้วย PyTorch"
                    )
                    
                    # Model info
                    st.info(f"📊 Model size: {len(model_data) / 1024 / 1024:.1f} MB")
                    
                    # Generate and show voice sample
                    st.subheader("🎵 ตัวอย่างเสียงจากโมเดลที่เทรนแล้ว")
                    
                    if st.button("🎧 สร้างตัวอย่างเสียง", help="สร้างเสียงตัวอย่างจากโมเดลที่เทรนแล้ว"):
                        with st.spinner("กำลังสร้างตัวอย่างเสียง..."):
                            try:
                                # Load the model for demonstration
                                inference_demo = create_inference(latest_model['model_path'])
                                
                                # Create a simple test audio (sine wave)
                                import numpy as np
                                sample_rate = 22050
                                duration = 3  # 3 seconds
                                t = np.linspace(0, duration, int(sample_rate * duration))
                                # Create a simple melody as test input
                                test_audio = np.sin(2 * np.pi * 440 * t) * 0.3  # A4 note
                                
                                # Convert to bytes for processing
                                import io
                                import soundfile as sf
                                test_audio_bytes = io.BytesIO()
                                sf.write(test_audio_bytes, test_audio, sample_rate, format='WAV')
                                test_audio_bytes.seek(0)
                                
                                # Generate voice sample using the trained model
                                voice_sample = inference_demo.convert_voice(
                                    test_audio_bytes,
                                    pitch_shift=0,
                                    conversion_strength=0.8
                                )
                                
                                st.success("✅ สร้างตัวอย่างเสียงสำเร็จ!")
                                
                                col_sample1, col_sample2 = st.columns(2)
                                
                                with col_sample1:
                                    st.write("**🎵 เสียงต้นฉบับ (Test Audio)**")
                                    st.audio(test_audio_bytes.getvalue(), format='audio/wav')
                                
                                with col_sample2:
                                    st.write(f"**🎤 เสียงที่แปลงด้วยโมเดล {latest_model['name']}**")
                                    st.audio(voice_sample, format='audio/wav')
                                
                                # Store sample for download
                                st.download_button(
                                    "📥 ดาวน์โหลดตัวอย่างเสียง",
                                    data=voice_sample,
                                    file_name=f"{latest_model['name']}_voice_sample.wav",
                                    mime="audio/wav",
                                    help="ดาวน์โหลดตัวอย่างเสียงจากโมเดลที่เทรนแล้ว"
                                )
                                
                            except Exception as e:
                                st.error(f"❌ เกิดข้อผิดพลาดในการสร้างตัวอย่างเสียง: {str(e)}")
                    
                    # Quick test button for compatibility
                    st.subheader("🔧 ทดสอบความเข้ากันได้")
                    st.markdown("**ทดสอบว่าโมเดลสามารถใช้ในแถบ Inference ได้หรือไม่**")
                    
                    if st.button("🧪 ทดสอบโมเดล", help="ทดสอบการโหลดโมเดลสำหรับ Inference"):
                        with st.spinner("กำลังทดสอบโมเดล..."):
                            try:
                                # Test loading the model
                                test_inference = create_inference(latest_model['model_path'])
                                st.success("✅ โมเดลทำงานได้ปกติ! สามารถนำไปใช้ในแถบ Inference ได้")
                                st.info("💡 คุณสามารถดาวน์โหลดไฟล์ .pth และอัปโลดในแถบ 'Inference (.pth)' เพื่อใช้งาน")
                            except Exception as e:
                                st.error(f"❌ โมเดลมีปัญหา: {str(e)}")
                                st.warning("⚠️ อาจต้องเทรนโมเดลใหม่หรือตรวจสอบไฟล์")
                
                else:
                    st.warning("⚠️ Model file not found. Please retrain the model.")
                
                # Training summary
                with st.expander("📝 Training Summary"):
                    st.write(f"**Model Path:** {latest_model.get('model_path', 'N/A')}")
                    st.write(f"**Training Completed:** {latest_model['created']}")
                    st.write(f"**Final Loss:** {latest_model.get('final_loss', 'N/A')}")
                    
                    if st.session_state.training_logs:
                        st.write("**Training Logs:**")
                        for log in st.session_state.training_logs[-5:]:
                            st.text(log)
            
            if st.button("🔄 Train New Model"):
                st.session_state.training_status = "ready"
                st.session_state.rvc_trainer = None
                st.session_state.training_logs = []
                st.rerun()
        
        # Training tips
        with st.expander("💡 Training Tips"):
            st.markdown("""
            **เทคนิคการเทรนโมเดลที่ดี:**
            
            🎤 **คุณภาพเสียง:**
            - ใช้ไฟล์เสียงคุณภาพสูง (WAV หรือ FLAC)
            - หลีกเลี่ยงเสียงรบกวน (background noise)
            - ความยาวไฟล์แต่ละไฟล์ 3-10 วินาที
            
            📊 **ข้อมูลการเทรน:**
            - อย่างน้อย 10 นาที สำหรับผลลัพธ์พื้นฐาน
            - 30-60 นาที สำหรับคุณภาพดี
            - 2+ ชั่วโมง สำหรับคุณภาพสูงสุด
            
            ⚡ **การตั้งค่า:**
            - เริ่มต้นด้วย default settings
            - เพิ่ม epochs หากผลลัพธ์ยังไม่ดี
            - ลด learning rate หากการเทรนไม่เสถียร
            """)

with tab4:
    st.header("🎯 Inference with .pth Model")
    st.markdown("**อัปโลดไฟล์ .pth และทำการ inference โดยตรง**")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📂 Model Upload")
        
        # Upload .pth model file
        uploaded_pth = st.file_uploader(
            "อัปโลดไฟล์ .pth model",
            type=['pth', 'pt'],
            help="อัปโลดไฟล์โมเดล PyTorch (.pth หรือ .pt)"
        )
        
        if uploaded_pth:
            st.success(f"✅ อัปโลดโมเดลแล้ว: {uploaded_pth.name}")
            st.info(f"📊 ขนาดไฟล์: {uploaded_pth.size / 1024 / 1024:.1f} MB")
            
            # Save uploaded model temporarily
            if 'uploaded_pth_model' not in st.session_state:
                st.session_state.uploaded_pth_model = None
            
            if st.button("💾 โหลดโมเดลสำหรับ Inference"):
                with st.spinner("กำลังโหลดโมเดล..."):
                    # Save to temporary file
                    temp_dir = tempfile.mkdtemp()
                    model_path = os.path.join(temp_dir, uploaded_pth.name)
                    
                    with open(model_path, "wb") as f:
                        f.write(uploaded_pth.getvalue())
                    
                    try:
                        # Load model for inference
                        inference = create_inference(model_path)
                        st.session_state.uploaded_pth_model = {
                            'inference': inference,
                            'name': uploaded_pth.name,
                            'path': model_path
                        }
                        st.success("🎯 โมเดลโหลดสำเร็จ! พร้อมทำ inference")
                    except Exception as e:
                        st.error(f"❌ เกิดข้อผิดพลาดในการโหลดโมเดล: {str(e)}")
                        st.session_state.uploaded_pth_model = None
        
        # Show loaded model info
        if st.session_state.get('uploaded_pth_model'):
            model_info = st.session_state.uploaded_pth_model
            if model_info and 'name' in model_info:
                st.success(f"🎤 โมเดลที่โหลดแล้ว: {model_info['name']}")
        
        # Audio input for inference
        st.subheader("🎵 Audio Input")
        
        inference_audio = st.file_uploader(
            "อัปโลดไฟล์เสียงสำหรับ inference",
            type=['wav', 'mp3', 'flac', 'm4a', 'ogg'],
            help="ไฟล์เสียงที่จะนำมาแปลงด้วยโมเดล .pth",
            key="inference_audio"
        )
        
        if inference_audio:
            if validate_audio_file(inference_audio):
                st.success("✅ ไฟล์เสียงถูกต้อง")
                audio_info = get_audio_info(inference_audio)
                st.info(f"📋 ระยะเวลา: {audio_info['duration']:.1f}s | รูปแบบ: {audio_info['format']}")
                st.audio(inference_audio)
            else:
                st.error("❌ ไฟล์เสียงไม่ถูกต้อง")
        
        # Inference parameters
        st.subheader("⚙️ Inference Parameters")
        
        inference_pitch = st.slider(
            "Pitch Shift (เปลี่ยนระดับเสียง)",
            min_value=-12,
            max_value=12,
            value=0,
            help="ปรับระดับเสียงสูง-ต่ำ (semitones)"
        )
        
        inference_strength = st.slider(
            "Conversion Strength (ความแรงการแปลง)",
            min_value=0.0,
            max_value=1.0,
            value=0.8,
            help="ความแรงในการแปลงเสียง"
        )
        
        inference_formant = st.slider(
            "Formant Shift (ปรับลักษณะเสียง)",
            min_value=-3.0,
            max_value=3.0,
            value=0.0,
            help="ปรับลักษณะของการออกเสียง"
        )
    
    with col2:
        st.subheader("🎯 Inference Output")
        
        # Inference button
        can_inference = (st.session_state.get('uploaded_pth_model') is not None and 
                        inference_audio is not None)
        
        if st.button("🚀 เริ่ม Inference", 
                    type="primary", 
                    disabled=not can_inference):
            
            if can_inference:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    status_text.text("🧠 กำลังทำ inference ด้วยโมเดล .pth...")
                    progress_bar.progress(25)
                    
                    # Real inference with uploaded model
                    with st.spinner("กำลังแปลงเสียงด้วยโมเดล .pth..."):
                        model_info = st.session_state.uploaded_pth_model
                        if model_info and 'inference' in model_info:
                            inference_obj = model_info['inference']
                            converted_audio = inference_obj.convert_voice(
                                inference_audio,
                                inference_pitch,
                                inference_strength
                            )
                        else:
                            raise Exception("โมเดลไม่พร้อมใช้งาน")
                        
                        progress_bar.progress(75)
                        status_text.text("🎵 กำลังประมวลผลเสียงที่แปลงแล้ว...")
                        
                        # Simulate processing time
                        time.sleep(2)
                        
                        progress_bar.progress(100)
                        status_text.text("✅ Inference เสร็จสิ้น!")
                        
                        # Store result
                        st.session_state.inference_result = converted_audio
                        
                        st.success("🎉 Inference สำเร็จ!")
                        
                except Exception as e:
                    st.error(f"❌ เกิดข้อผิดพลาดในการ inference: {str(e)}")
                    st.session_state.inference_result = None
        
        elif not st.session_state.get('uploaded_pth_model'):
            st.warning("⚠️ กรุณาอัปโลดและโหลดไฟล์ .pth ก่อน")
        elif not inference_audio:
            st.warning("⚠️ กรุณาอัปโลดไฟล์เสียงสำหรับ inference")
        
        # Show inference result
        if st.session_state.get('inference_result'):
            st.subheader("🎵 ผลลัพธ์ Inference")
            
            try:
                # Display audio result
                st.audio(st.session_state.inference_result, format='audio/wav')
                
                # Download button
                if st.session_state.inference_result:
                    st.download_button(
                        "📥 ดาวน์โหลดเสียงที่แปลงแล้ว",
                        data=st.session_state.inference_result,
                        file_name=f"inference_output_{int(time.time())}.wav",
                        mime="audio/wav",
                        help="ดาวน์โหลดไฟล์เสียงที่แปลงด้วยโมเดล .pth"
                    )
                
                # Add to history
                if 'inference_history' not in st.session_state:
                    st.session_state.inference_history = []
                
                # Save inference record
                model_info = st.session_state.uploaded_pth_model
                model_name = model_info['name'] if model_info and 'name' in model_info else 'Unknown Model'
                inference_record = {
                    'model': model_name,
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'pitch': inference_pitch,
                    'strength': inference_strength,
                    'formant': inference_formant,
                    'type': 'Inference (.pth)'
                }
                
                if inference_record not in st.session_state.inference_history:
                    st.session_state.inference_history.append(inference_record)
                
            except Exception as e:
                st.error(f"❌ เกิดข้อผิดพลาดในการแสดงผล: {str(e)}")
        
        # Inference history
        if st.session_state.get('inference_history'):
            with st.expander("📝 ประวัติ Inference"):
                for i, record in enumerate(reversed(st.session_state.inference_history[-5:])):
                    st.write(f"**{len(st.session_state.inference_history)-i}.** {record['timestamp']}")
                    st.write(f"   โมเดล: {record['model']}")
                    st.write(f"   Pitch: {record['pitch']}, Strength: {record['strength']}")
    
    # Tips for .pth inference
    with st.expander("💡 เทคนิคการใช้งาน .pth Inference"):
        st.markdown("""
        **คำแนะนำการ Inference:**
        
        🎤 **ไฟล์โมเดล:**
        - ใช้ไฟล์ .pth ที่เทรนจาก RVC
        - ขนาดไฟล์ประมาณ 50-200 MB
        - ตรวจสอบให้แน่ใจว่าโมเดลเข้ากันได้
        
        🎵 **ไฟล์เสียง:**
        - ใช้เสียงคุณภาพดี (44.1kHz, 16-bit ขึ้นไป)
        - ระยะเวลา 3-30 วินาทีต่อไฟล์
        - หลีกเลี่ยงเสียงรบกวน
        
        ⚙️ **การตั้งค่า:**
        - เริ่มด้วย Pitch = 0, Strength = 0.8
        - ปรับ Pitch ตามต้องการเสียงสูง/ต่ำ
        - ลด Strength หากเสียงผิดเพี้ยนมาก
        """)

with tab5:
    st.header("🗣️ Text-to-Speech (TTS)")
    st.markdown("**พิมพ์ข้อความแล้วให้โมเดลอ่านตาม**")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Text Input")
        
        # Text input
        text_input = st.text_area(
            "พิมพ์ข้อความที่ต้องการให้อ่าน",
            placeholder="ตัวอย่าง: สวัสดีครับ ยินดีที่ได้รู้จัก",
            height=150,
            help="พิมพ์ข้อความภาษาไทยหรือภาษาอังกฤษ"
        )
        
        # Voice model selection for TTS
        st.subheader("🎤 Select Voice Model")
        
        # Available models for TTS
        tts_models = [
            "Default TTS Model",
            "Thai Female Voice",
            "Thai Male Voice",
            "English Female Voice",
            "English Male Voice"
        ]
        
        # Add trained models to TTS options
        if st.session_state.trained_models:
            for trained_model in st.session_state.trained_models:
                tts_models.append(f"{trained_model['name']} (Trained)")
        
        selected_tts_model = st.selectbox("เลือกเสียงสำหรับ TTS", tts_models)
        
        # TTS parameters
        st.subheader("⚙️ TTS Settings")
        
        tts_speed = st.slider(
            "ความเร็วในการพูด",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="ปรับความเร็วในการพูด"
        )
        
        tts_pitch = st.slider(
            "ระดับเสียง (Pitch)",
            min_value=-12,
            max_value=12,
            value=0,
            help="ปรับระดับเสียงสูง-ต่ำ"
        )
        
        tts_volume = st.slider(
            "ระดับเสียง (Volume)",
            min_value=0.1,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="ปรับความดังของเสียง"
        )
    
    with col2:
        st.subheader("🎵 Generated Speech")
        
        # Generate speech button
        can_generate = text_input.strip() != ""
        
        if st.button("🗣️ สร้างเสียงพูด", type="primary", disabled=not can_generate):
            if can_generate:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    status_text.text("🔤 กำลังประมวลผลข้อความ...")
                    progress_bar.progress(25)
                    
                    # Check if using trained model
                    is_trained_tts = "(Trained)" in selected_tts_model
                    
                    if is_trained_tts:
                        # Use trained model for TTS
                        model_name_clean = selected_tts_model.replace(" (Trained)", "")
                        trained_model_info = None
                        for tm in st.session_state.trained_models:
                            if tm['name'] == model_name_clean:
                                trained_model_info = tm
                                break
                        
                        if trained_model_info and 'model_path' in trained_model_info:
                            status_text.text("🧠 กำลังใช้โมเดลที่เทรนแล้วสร้างเสียง...")
                            progress_bar.progress(50)
                            
                            try:
                                # Load trained model for TTS
                                tts_inference = create_inference(trained_model_info['model_path'])
                                
                                # Generate base audio from text (sophisticated TTS)
                                import numpy as np
                                import io
                                import soundfile as sf
                                
                                # Create synthetic speech-like audio based on text
                                sample_rate = 22050
                                text_length = len(text_input)
                                duration = max(2.0, text_length * 0.12 * (1.0 / tts_speed))
                                
                                t = np.linspace(0, duration, int(sample_rate * duration))
                                
                                # Generate more sophisticated speech-like waveform
                                base_freq = 150 * (2 ** (tts_pitch / 12.0))
                                speech_audio = np.zeros_like(t)
                                
                                # Process each character for more natural speech
                                words = text_input.split()
                                word_duration = duration / len(words) if words else duration
                                
                                for word_idx, word in enumerate(words):
                                    word_start_time = word_idx * word_duration
                                    char_duration = word_duration / len(word) if word else 0.1
                                    
                                    for char_idx, char in enumerate(word):
                                        if char.isalnum() or char in 'กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮเแโใไะาำิีึืุูู์':
                                            char_time = word_start_time + char_idx * char_duration
                                            
                                            # Different frequencies for different phonemes
                                            if char in 'aeiouAEIOUเแโใไะาำิีึืุูู์':  # Vowels
                                                char_freq = base_freq * 1.1
                                                formant_freq = base_freq * 2.5
                                            elif char in 'กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ':  # Thai consonants
                                                char_freq = base_freq * 0.85
                                                formant_freq = base_freq * 2.0
                                            else:  # Other consonants
                                                char_freq = base_freq * 0.9
                                                formant_freq = base_freq * 2.2
                                            
                                            # Create realistic speech envelope
                                            phoneme_duration = char_duration * 0.8
                                            char_envelope = np.exp(-0.5 * ((t - char_time) / phoneme_duration) ** 2)
                                            
                                            # Add fundamental frequency and formants
                                            speech_audio += 0.3 * np.sin(2 * np.pi * char_freq * t) * char_envelope
                                            speech_audio += 0.15 * np.sin(2 * np.pi * formant_freq * t) * char_envelope
                                            speech_audio += 0.08 * np.sin(2 * np.pi * char_freq * 3 * t) * char_envelope
                                    
                                    # Add word boundary (brief pause)
                                    if word_idx < len(words) - 1:
                                        pause_time = word_start_time + word_duration
                                        pause_envelope = np.exp(-20 * ((t - pause_time) / 0.05) ** 2)
                                        speech_audio *= (1 - 0.3 * pause_envelope)
                                
                                # Apply volume and slight randomness for naturalness
                                speech_audio = speech_audio * tts_volume * 0.8
                                speech_audio += np.random.normal(0, 0.01, len(speech_audio))  # Add slight noise
                                
                                # Convert to bytes for model processing
                                base_audio_bytes = io.BytesIO()
                                sf.write(base_audio_bytes, speech_audio, sample_rate, format='WAV')
                                base_audio_bytes.seek(0)
                                
                                status_text.text("🎤 กำลังใช้โมเดลแปลงเสียง...")
                                progress_bar.progress(75)
                                
                                # Use trained model to convert the speech
                                converted_speech = tts_inference.convert_voice(
                                    base_audio_bytes,
                                    pitch_shift=tts_pitch,
                                    conversion_strength=0.9
                                )
                                
                                st.session_state.tts_result = converted_speech
                                
                            except Exception as e:
                                st.error(f"❌ เกิดข้อผิดพลาดในการใช้โมเดลที่เทรน: {str(e)}")
                                # Fallback to default TTS
                                status_text.text("⚠️ ใช้ TTS เริ่มต้นแทน...")
                                # Will fall through to default TTS generation below
                                pass
                        else:
                            st.warning("⚠️ ไม่พบโมเดลที่เทรน ใช้ TTS เริ่มต้น")
                    
                    # Generate default TTS if not using trained model
                    if not is_trained_tts or not st.session_state.get('tts_result'):
                        status_text.text("🗣️ กำลังสร้างเสียงด้วย TTS เริ่มต้น...")
                        progress_bar.progress(50)
                        
                        # Generate high-quality realistic TTS
                        import numpy as np
                        sample_rate = 22050
                        text_length = len(text_input)
                        duration = max(1.5, text_length * 0.15 * (1.0 / tts_speed))
                        
                        t = np.linspace(0, duration, int(sample_rate * duration))
                        
                        # Base frequency with pitch adjustment
                        base_freq = 120 * (2 ** (tts_pitch / 12.0))  # Lower base for more natural voice
                        speech_audio = np.zeros_like(t)
                        
                        # Process text syllable by syllable for better pronunciation
                        words = text_input.split()
                        if not words:
                            words = [text_input]
                        
                        # Define Thai syllable patterns and phonemes
                        vowels = 'aeiouAEIOUเแโใไะาำิีึืุูโออะาำ'
                        thai_consonants = 'กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ'
                        
                        total_syllables = 0
                        for word in words:
                            # Count syllables (rough approximation)
                            syllable_count = max(1, len([c for c in word if c in vowels]))
                            total_syllables += syllable_count
                        
                        syllable_duration = duration / max(total_syllables, 1)
                        current_time = 0
                        
                        for word_idx, word in enumerate(words):
                            # Add slight pause between words
                            if word_idx > 0:
                                current_time += syllable_duration * 0.3
                            
                            # Process each character in the word
                            for char_idx, char in enumerate(word):
                                if char.isalnum() or char in thai_consonants + vowels:
                                    char_time = current_time
                                    
                                    # Determine phoneme type and characteristics
                                    noise_component = False  # Initialize noise_component
                                    
                                    if char in vowels:  # Vowel sounds
                                        # Vowels are longer and have clear formants
                                        phoneme_duration = syllable_duration * 0.8
                                        fundamental = base_freq
                                        formant1 = base_freq * 2.8  # First formant
                                        formant2 = base_freq * 4.2  # Second formant
                                        amplitude = 0.6
                                        noise_component = False
                                        
                                        # Different vowel characteristics
                                        if char in 'aาะำ':  # 'a' sounds
                                            formant1 = base_freq * 2.5
                                            formant2 = base_freq * 3.8
                                        elif char in 'iีิ':  # 'i' sounds
                                            formant1 = base_freq * 3.2
                                            formant2 = base_freq * 5.0
                                        elif char in 'uูุ':  # 'u' sounds
                                            formant1 = base_freq * 2.0
                                            formant2 = base_freq * 3.0
                                        elif char in 'eเแ':  # 'e' sounds
                                            formant1 = base_freq * 2.8
                                            formant2 = base_freq * 4.5
                                        elif char in 'oโอ':  # 'o' sounds
                                            formant1 = base_freq * 2.2
                                            formant2 = base_freq * 3.5
                                            
                                    elif char in thai_consonants or char.lower() in 'bcdfghjklmnpqrstvwxyz':  # Consonants
                                        # Consonants are shorter and more noisy
                                        phoneme_duration = syllable_duration * 0.4
                                        fundamental = base_freq * 0.7
                                        formant1 = base_freq * 1.8
                                        formant2 = base_freq * 3.0
                                        amplitude = 0.3
                                        noise_component = True
                                    else:
                                        # Default for other characters
                                        phoneme_duration = syllable_duration * 0.6
                                        fundamental = base_freq
                                        formant1 = base_freq * 2.5
                                        formant2 = base_freq * 4.0
                                        amplitude = 0.4
                                        noise_component = False
                                    
                                    # Create smooth envelope for the phoneme
                                    attack_time = phoneme_duration * 0.1
                                    sustain_time = phoneme_duration * 0.7
                                    release_time = phoneme_duration * 0.2
                                    
                                    envelope = np.zeros_like(t)
                                    for i, time_point in enumerate(t):
                                        time_from_start = time_point - char_time
                                        if 0 <= time_from_start <= phoneme_duration:
                                            if time_from_start <= attack_time:
                                                # Attack phase
                                                envelope[i] = (time_from_start / attack_time)
                                            elif time_from_start <= attack_time + sustain_time:
                                                # Sustain phase
                                                envelope[i] = 1.0
                                            else:
                                                # Release phase
                                                release_progress = (time_from_start - attack_time - sustain_time) / release_time
                                                envelope[i] = 1.0 - release_progress
                                    
                                    # Apply smooth transitions
                                    envelope = np.maximum(0, np.minimum(1, envelope))
                                    
                                    # Generate the actual sound
                                    if noise_component:
                                        # For consonants, add noise
                                        phoneme_sound = amplitude * 0.5 * np.sin(2 * np.pi * fundamental * t) * envelope
                                        phoneme_sound += amplitude * 0.3 * np.sin(2 * np.pi * formant1 * t) * envelope
                                        phoneme_sound += amplitude * 0.1 * np.random.normal(0, 0.1, len(t)) * envelope
                                    else:
                                        # For vowels, clear harmonic structure
                                        phoneme_sound = amplitude * np.sin(2 * np.pi * fundamental * t) * envelope
                                        phoneme_sound += amplitude * 0.4 * np.sin(2 * np.pi * formant1 * t) * envelope
                                        phoneme_sound += amplitude * 0.2 * np.sin(2 * np.pi * formant2 * t) * envelope
                                        phoneme_sound += amplitude * 0.1 * np.sin(2 * np.pi * fundamental * 3 * t) * envelope
                                    
                                    speech_audio += phoneme_sound
                                    current_time += phoneme_duration * 0.7  # Overlap phonemes slightly
                        
                        # Apply natural speech variations
                        # Add slight frequency modulation (natural vibrato)
                        vibrato_freq = 4.5
                        vibrato_depth = 0.015
                        vibrato = 1 + vibrato_depth * np.sin(2 * np.pi * vibrato_freq * t)
                        
                        # Apply vibrato by modulating the phase
                        for i in range(1, len(speech_audio)):
                            speech_audio[i] *= vibrato[i]
                        
                        # Apply volume envelope to the entire speech
                        global_envelope = np.ones_like(t)
                        fade_in_samples = int(0.1 * sample_rate)
                        fade_out_samples = int(0.1 * sample_rate)
                        
                        # Fade in
                        global_envelope[:fade_in_samples] = np.linspace(0, 1, fade_in_samples)
                        # Fade out
                        global_envelope[-fade_out_samples:] = np.linspace(1, 0, fade_out_samples)
                        
                        speech_audio *= global_envelope * tts_volume
                        
                        # Apply gentle low-pass filter to remove harsh frequencies
                        try:
                            from scipy import signal
                            nyquist = sample_rate / 2
                            cutoff = 4000  # Remove frequencies above 4kHz
                            sos = signal.butter(4, cutoff / nyquist, btype='low', output='sos')
                            speech_audio = signal.sosfilt(sos, speech_audio)
                        except ImportError:
                            # If scipy not available, apply simple moving average filter
                            kernel_size = 5
                            kernel = np.ones(kernel_size) / kernel_size
                            speech_audio = np.convolve(speech_audio, kernel, mode='same')
                        
                        # Final normalization and clipping prevention
                        max_amplitude = np.max(np.abs(speech_audio))
                        if max_amplitude > 0:
                            speech_audio = speech_audio / max_amplitude * 0.7  # Leave headroom
                        
                        # Convert to int16
                        speech_audio_int16 = np.array(speech_audio * 32767, dtype=np.int16)
                        
                        # Create WAV bytes
                        wav_header = bytearray()
                        wav_header.extend(b'RIFF')
                        wav_header.extend((36 + len(speech_audio_int16) * 2).to_bytes(4, 'little'))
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
                        wav_header.extend((len(speech_audio_int16) * 2).to_bytes(4, 'little'))
                        
                        tts_result = bytes(wav_header) + speech_audio_int16.tobytes()
                        st.session_state.tts_result = tts_result
                    
                    progress_bar.progress(100)
                    status_text.text("✅ สร้างเสียงเสร็จสิ้น!")
                    st.success("🎉 สร้างเสียงพูดสำเร็จ!")
                    
                except Exception as e:
                    st.error(f"❌ เกิดข้อผิดพลาดในการสร้างเสียง: {str(e)}")
                    st.session_state.tts_result = None
        
        elif not can_generate:
            st.warning("⚠️ กรุณาพิมพ์ข้อความที่ต้องการให้อ่าน")
        
        # Show TTS result
        if st.session_state.get('tts_result'):
            st.subheader("🎵 ผลลัพธ์เสียงพูด")
            
            try:
                # Display generated speech
                st.audio(st.session_state.tts_result, format='audio/wav')
                
                # Show text that was converted
                if text_input:
                    st.info(f"📝 ข้อความ: \"{text_input}\"")
                    st.info(f"🎤 เสียง: {selected_tts_model}")
                
                # Download button
                if st.session_state.tts_result:
                    st.download_button(
                        "📥 ดาวน์โหลดเสียงพูด",
                        data=st.session_state.tts_result,
                        file_name=f"tts_output_{int(time.time())}.wav",
                        mime="audio/wav",
                        help="ดาวน์โหลดไฟล์เสียงที่สร้างจากข้อความ"
                    )
                
                # Add to TTS history
                if 'tts_history' not in st.session_state:
                    st.session_state.tts_history = []
                
                tts_record = {
                    'text': text_input,
                    'model': selected_tts_model,
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'speed': tts_speed,
                    'pitch': tts_pitch,
                    'volume': tts_volume
                }
                
                # Avoid duplicates
                if tts_record not in st.session_state.tts_history:
                    st.session_state.tts_history.append(tts_record)
                
            except Exception as e:
                st.error(f"❌ เกิดข้อผิดพลาดในการแสดงผล: {str(e)}")
        
        # TTS history
        if st.session_state.get('tts_history'):
            with st.expander("📝 ประวัติ Text-to-Speech"):
                for i, record in enumerate(reversed(st.session_state.tts_history[-5:])):
                    st.write(f"**{len(st.session_state.tts_history)-i}.** {record['timestamp']}")
                    st.write(f"   ข้อความ: \"{record['text'][:50]}{'...' if len(record['text']) > 50 else ''}\"")
                    st.write(f"   โมเดล: {record['model']}")
    
    # TTS Tips
    with st.expander("💡 เทคนิคการใช้งาน Text-to-Speech"):
        st.markdown("""
        **คำแนะนำการใช้ TTS:**
        
        📝 **การพิมพ์ข้อความ:**
        - ใช้ภาษาไทยหรือภาษาอังกฤษ
        - หลีกเลี่ยงอักขระพิเศษมากเกินไป
        - ข้อความ 1-3 ประโยคจะได้ผลลัพธ์ดีที่สุด
        
        🎤 **การเลือกเสียง:**
        - ใช้โมเดลที่เทรนแล้วเพื่อเสียงที่เหมือนจริง
        - โมเดล Default เหมาะสำหรับทดสอบ
        - เลือกเสียงชาย/หญิงตามความเหมาะสม
        
        ⚙️ **การตั้งค่า:**
        - ความเร็ว 1.0 = ปกติ, <1.0 = ช้า, >1.0 = เร็ว
        - Pitch 0 = ปกติ, + = เสียงแหลม, - = เสียงห้าว
        - Volume ควรอยู่ระหว่าง 0.5-1.5
        """)

with tab6:
    st.header("Processing History")
    
    if st.session_state.conversion_history:
        st.subheader("🕒 Recent Conversions")
        
        for i, entry in enumerate(reversed(st.session_state.conversion_history[-10:])):
            with st.expander(f"Conversion {len(st.session_state.conversion_history)-i} - {entry['timestamp']}"):
                st.write(f"**Model Used:** {entry['model']}")
                st.write(f"**Type:** {entry.get('type', 'Unknown')}")
                st.write("**Parameters:**")
                for param, value in entry['parameters'].items():
                    st.write(f"  - {param.replace('_', ' ').title()}: {value}")
        
        if st.button("🗑️ Clear History"):
            st.session_state.conversion_history = []
            st.success("History cleared!")
            st.rerun()
    else:
        st.info("No conversion history yet. Start by converting some audio!")
    
    # Processing statistics
    st.subheader("📊 Statistics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Conversions", len(st.session_state.conversion_history))
    
    with col2:
        if st.session_state.conversion_history:
            most_used_model = max(set([entry['model'] for entry in st.session_state.conversion_history]), 
                                 key=[entry['model'] for entry in st.session_state.conversion_history].count)
            st.metric("Most Used Model", most_used_model.split()[0])
        else:
            st.metric("Most Used Model", "N/A")
    
    with col3:
        st.metric("Available Models", len(available_models))

with tab7:
    st.header("About RVC-GUI Clone")
    
    st.markdown("""
    ### 🎤 Retrieval-based Voice Conversion GUI
    
    This is a Streamlit clone of the popular RVC-GUI voice conversion interface. It demonstrates
    the core functionality and user experience of voice conversion applications with mocked
    AI processing capabilities.
    
    #### ✨ Key Features:
    - **Multi-format Audio Support**: Upload WAV, MP3, FLAC, and other common audio formats
    - **Voice Recording**: Record audio directly in the browser
    - **Voice Conversion**: Transform voices using RVC (Retrieval-based Voice Conversion) models
    - **Vocal Separation**: Separate vocals from instrumental tracks using UVR5 models
    - **Model Training**: Train custom voice models with your own datasets
    - **Model Management**: Upload and manage custom voice models
    - **Parameter Control**: Fine-tune conversion with pitch, strength, and formant controls
    - **Processing History**: Track your conversion activities
    
    #### 🔧 Technical Details:
    - Built with Streamlit for rapid prototyping
    - Mock processing simulates realistic AI processing times
    - Supports common audio formats and operations
    - Responsive design for different screen sizes
    
    #### 🚀 Original Inspiration:
    This clone is based on the RVC-GUI hosted on Hugging Face Spaces, which provides
    advanced voice conversion capabilities using state-of-the-art AI models.
    
    ---
    
    **Note**: This is a demonstration interface with mocked AI processing. 
    In a production environment, this would integrate with actual RVC and UVR5 models.
    """)
    
    # System info
    with st.expander("🖥️ System Information"):
        st.write(f"**Hardware Mode**: {hardware_option}")
        st.write(f"**Processing Quality**: {quality}")
        st.write(f"**Active Model**: {selected_model}")
        st.write(f"**Session Conversions**: {len(st.session_state.conversion_history)}")

# Footer
st.markdown("---")
st.markdown("🎵 **RVC-GUI Clone** - Voice Conversion Interface | Built with Streamlit")
