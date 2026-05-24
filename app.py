import gradio as gr
import numpy as np
import tensorflow as tf
import json
from PIL import Image, ImageDraw
import os

print("Loading ASL model...")
model = tf.keras.models.load_model("best_asl_mobilenetv2.keras")

with open("asl_class_indices.json") as f:
    class_names = json.load(f)

print(f"Model ready. Classes: {class_names}")

# ── SHIFTED GREEN BOUNDING BOX GUIDE DIMENSIONS (LOWERED VERTICALLY) ──────
# Moved top from 60 to 140, and bottom from 360 to 440 to accommodate a sitting posture
BOX_TOP, BOX_LEFT, BOX_BOTTOM, BOX_RIGHT = 140, 60, 440, 360

def preprocess_crop(pil_img: Image.Image) -> np.ndarray:
    """Crops the region inside the green guide box and prepares it for MobileNetV2."""
    cropped_img = pil_img.crop((BOX_LEFT, BOX_TOP, BOX_RIGHT, BOX_BOTTOM))
    resized_img = cropped_img.convert("RGB").resize((200, 200))
    arr = np.array(resized_img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# ── LIVE WEBCAM INFERENCE PIPELINE ──────────────────────────────────────────
def run_live_inference(frame, current_sentence, auto_append, min_confidence, last_letter):
    if frame is None:
        return "-", 0.0, [], current_sentence, None, last_letter

    pil_img = Image.fromarray(frame.astype('uint8'), 'RGB')
    
    batch = preprocess_crop(pil_img)
    preds = model.predict(batch, verbose=0)[0]
    idx = int(np.argmax(preds))
    letter = class_names[idx]
    confidence = float(preds[idx]) * 100

    top5_idx = np.argsort(preds)[::-1][:5]
    bar_df = [[class_names[i], float(preds[i])] for i in top5_idx]

    draw = ImageDraw.Draw(pil_img)
    draw.rectangle([BOX_LEFT, BOX_TOP, BOX_RIGHT, BOX_BOTTOM], outline="#00FF00", width=4)
    annotated_frame = np.array(pil_img)

    new_sentence = current_sentence if current_sentence is not None else ""
    
    if letter in ["nothing", "nothing_test"] and confidence > 50.0:
        last_letter = ""  
    
    elif auto_append and confidence >= min_confidence:  
        if letter != last_letter:
            if letter == "space":
                if new_sentence and not new_sentence.endswith(" "):
                    new_sentence += " "
            elif letter == "del":
                if len(new_sentence) > 0:
                    new_sentence = new_sentence[:-1]
            elif letter not in ["nothing", "nothing_test"]:
                new_sentence += letter
                
            last_letter = letter

    return letter, confidence, bar_df, new_sentence, annotated_frame, last_letter


# ── REFERENCE DICTIONARY SEQUENCE GENERATOR ─────────────────────────────────
def generate_word_signs(input_word):
    if not input_word:
        return []
    
    folder_name = "asl_alphabet_test"
    gallery_items = []
    normalized_input = input_word.strip()
    
    i = 0
    while i < len(normalized_input):
        if normalized_input[i:].upper().startswith("SPACE"):
            char_token = "space"
            display_label = "Space"
            i += 5
        elif normalized_input[i:].upper().startswith("DEL"):
            char_token = "del"
            display_label = "Delete"
            i += 3
        elif normalized_input[i:].upper().startswith("NOTHING"):
            char_token = "nothing"
            display_label = "Nothing"
            i += 7
        else:
            char_token = normalized_input[i].upper()
            display_label = char_token
            i += 1
            
        if char_token.isspace():
            continue
            
        img_filename = f"{char_token}_test.jpg"
        full_path = os.path.join(folder_name, img_filename)
        
        if os.path.exists(full_path):
            try:
                img = Image.open(full_path)
                gallery_items.append((img, f"Letter: {display_label}"))
            except Exception as e:
                print(f"Error opening image {full_path}: {e}")
        else:
            print(f"⚠️ Reference file path missing: {full_path}")
            
    return gallery_items

def append_letter(current_text, letter_to_add):
    if current_text is None:
        current_text = ""
    return current_text + letter_to_add


# ── UI LAYOUT DESIGN & THEME CONFIGURATION ──────────────────────────────────
CSS = """
.container { max-width: 1200px; margin: auto; padding: 2rem 1rem; }
.text-center { text-align: center; }
.main-title { font-weight: 900 !important; font-size: 2.25rem !important; color: #1A202C !important; letter-spacing: -0.05em; margin-bottom: 0.5rem; }
.section-header { font-weight: 800 !important; font-size: 1.25rem !important; color: #2D3748 !important; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 10px; border-bottom: 2px solid #E2E8F0; padding-bottom: 5px; }
.letter-btn { min-width: 38px !important; font-weight: bold !important; text-align: center; margin: 2px; padding: 4px !important; border-radius: 6px !important; }
.special-btn { font-weight: bold !important; background-color: #EDF2F7 !important; margin: 2px; border-radius: 6px !important; }
.sandbox-card { border: 1px solid #E2E8F0; border-radius: 12px; padding: 20px; background-color: #F8FAFC; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
.engine-card { border: 1px solid #CBD5E1; border-radius: 12px; padding: 20px; background-color: #FFFFFF; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); margin-top: 20px; }
.metrics-card { border: 1px solid #E2E8F0; border-radius: 12px; padding: 20px; background-color: #FFFFFF; margin-top: 20px; }
.guide-card { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px; padding: 15px; margin-bottom: 15px; }
.guide-title { font-weight: 800 !important; font-size: 1.1rem !important; color: #1A202C !important; text-transform: uppercase; margin-bottom: 8px; }
"""

with gr.Blocks(title="ASL Real-Time Suite", css=CSS) as demo:
    gr.Markdown(
        """
        <div class="text-center">
            <h1 class="main-title">American Sign Language Real-Time Translator</h1>
            <p style="color: #4A5568; font-size: 1.15rem; font-weight: 500; margin-bottom: 1.5rem;">Live Neural Streaming Engine & Interactive Sandbox</p>
        </div>
        """
    )
    
    append_lock_state = gr.State("")

    # ── ROW 1: CAMERA SIDE-BY-SIDE WITH THE REFERENCE DICTIONARY ─────────────────
    with gr.Row():
        # Left Side Column: Camera Inputs and Adjustments
        with gr.Column(scale=1):
            with gr.Group(elem_classes=["guide-card"]):
                gr.Markdown(
                    """
                    <div class="guide-title">Webcam Guide</div>
                    
                    Position your hand inside the lowered **Green Box**. High confidence signs automatically append below.
                    """
                )
            webcam_img = gr.Image(sources=["webcam"], type="numpy", label="Live Camera Input", streaming=True)
            output_feed = gr.Image(type="numpy", label="Processed Model View Box Overlay")
            
            with gr.Row():
                auto_webcam = gr.Checkbox(value=True, label="Auto-Append Signs")
                confidence_slider = gr.Slider(minimum=10.0, maximum=95.0, value=75.0, step=5.0, label="Append Threshold")

        # Right Side Column: Sandbox Dictionary Pictures 
        with gr.Column(scale=1):
            with gr.Group(elem_classes=["sandbox-card"]):
                gr.Markdown("<div class='section-header'>ASL Dictionary</div>")
                
                word_input = gr.Textbox(
                    label="Type a word/letter below to see its reference sign instantly:", 
                    placeholder="Type here to show target handshapes...",
                    interactive=True
                )
                
                gr.Markdown("<div style='font-weight: 700; color: #4A5568; margin-bottom: 6px;'>Target Reference Signs Matrix</div>")
                sign_gallery = gr.Gallery(
                    label="Assembled Word Reference Signs", 
                    show_label=False, 
                    columns=4, 
                    rows=2, 
                    height="280px",
                    object_fit="contain"
                )
                
                gr.Markdown("<div style='font-weight: 600; font-size: 0.85rem; color: #718096; margin-top: 10px; margin-bottom: 5px;'>Quick Keyboard Input:</div>")
                with gr.Row():
                    for char in ["A", "B", "C", "D", "E", "F", "G"]:
                        gr.Button(char, elem_classes=["letter-btn"], size="sm").click(fn=lambda t, c=char: append_letter(t, c), inputs=[word_input], outputs=[word_input])
                with gr.Row():
                    for char in ["H", "I", "J", "K", "L", "M", "N"]:
                        gr.Button(char, elem_classes=["letter-btn"], size="sm").click(fn=lambda t, c=char: append_letter(t, c), inputs=[word_input], outputs=[word_input])
                with gr.Row():
                    for char in ["O", "P", "Q", "R", "S", "T", "U"]:
                        gr.Button(char, elem_classes=["letter-btn"], size="sm").click(fn=lambda t, c=char: append_letter(t, c), inputs=[word_input], outputs=[word_input])
                with gr.Row():
                    for char in ["V", "W", "X", "Y", "Z"]:
                        gr.Button(char, elem_classes=["letter-btn"], size="sm").click(fn=lambda t, c=char: append_letter(t, c), inputs=[word_input], outputs=[word_input])
                with gr.Row():
                    btn_space = gr.Button("SPACE", elem_classes=["special-btn"], size="sm")
                    btn_del = gr.Button("DEL", elem_classes=["special-btn"], size="sm")
                    btn_nothing = gr.Button("NOTHING", elem_classes=["special-btn"], size="sm")

    # ── ROW 2: LIVE TEXT TRANSLATION OUTPUT CANVAS ────────────────────────────────
    with gr.Group(elem_classes=["engine-card"]):
        gr.Markdown("<div class='section-header'>Spelled Output Processing Engine</div>")
        sentence_box = gr.Textbox(
            label="Assembled Live Translation Sentence", 
            placeholder="Webcam letters will append here automatically...", 
            interactive=True
        )
        btn_clear = gr.Button("Reset Text Canvas", variant="stop")

    # ── ROW 3: PROBABILITIES & METRICS MATRICES (MOVED TO THE BOTTOM) ─────────────
    with gr.Group(elem_classes=["metrics-card"]):
        gr.Markdown("<div class='section-header'>Real-Time Classification Probabilities</div>")
        with gr.Row():
            with gr.Column(scale=1):
                result_label = gr.Label(label="Detected Sign Character", value="-")
            with gr.Column(scale=1):
                conf_bar = gr.Label(label="Confidence Matrix Group")
            with gr.Column(scale=2):
                top5_chart = gr.Dataframe(headers=["Class Sign", "Probability Conf"], datatype=["str", "number"])


    # ── WEBCAM REAL-TIME LOOP EVENT BINDER ──────────────────────────────────
    webcam_img.stream(
        fn=run_live_inference,
        inputs=[webcam_img, sentence_box, auto_webcam, confidence_slider, append_lock_state],
        outputs=[result_label, conf_bar, top5_chart, sentence_box, output_feed, append_lock_state],
        show_progress="none"
    )

    # Special Control Sandbox Button Clicks
    btn_space.click(fn=lambda t: append_letter(t, "SPACE"), inputs=[word_input], outputs=[word_input])
    btn_del.click(fn=lambda t: append_letter(t, "DEL"), inputs=[word_input], outputs=[word_input])
    btn_nothing.click(fn=lambda t: append_letter(t, "NOTHING"), inputs=[word_input], outputs=[word_input])

    # Dynamic gallery reference auto-update trigger
    word_input.change(fn=generate_word_signs, inputs=[word_input], outputs=[sign_gallery])

    # Reset Canvas Action
    def reset_system():
        return "", "", []
    btn_clear.click(fn=reset_system, outputs=[sentence_box, word_input, sign_gallery])

# Launch on port 7861 cleanly
demo.launch(share=False)