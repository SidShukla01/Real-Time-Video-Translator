import os
import io
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from docx import Document
from fpdf import FPDF
import uvicorn

app = FastAPI()

print("Loading Whisper model (small.en)...")
whisper_model = WhisperModel("small.en", device="cpu", compute_type="int8")

print("Loading Summarization model...")
tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
summary_model = AutoModelForSeq2SeqLM.from_pretrained("sshleifer/distilbart-cnn-12-6")

KNOWN_HALLUCINATIONS = [
    "I love myself so much.", 
    "Thank you.", 
    "Thank you for watching.", 
    "Please subscribe.",
    
]

@app.websocket("/ws/transcribe")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket connection established.")
    
    try:
        while True:
            message = await websocket.receive()
            
            if message.get("text") == "PROCESS_NOW":
                print("Manual process triggered.")
                continue

            if message.get("bytes"):
                audio_length = len(message["bytes"])
                print(f"Received {audio_length} bytes of audio. Processing...")
                
                await websocket.send_json({"status": "processing"})
                
                audio_data = io.BytesIO(message["bytes"])
                
                try:
                    segments, _ = whisper_model.transcribe(
                        audio_data, 
                        beam_size=5,
                        language="en", 
                        condition_on_previous_text=False,
                        initial_prompt="This is a technical meeting transcript. Speakers include Siddharth Shukla.",
                        vad_filter=False,
                        vad_parameters=dict(min_silence_duration_ms=300)
                    )
                    
                    transcription = " ".join([segment.text for segment in segments]).strip()
                    print(f"Whisper heard: '{transcription}'")
                    
                    if transcription and transcription not in KNOWN_HALLUCINATIONS:
                        await websocket.send_json({
                            "status": "success", 
                            "text": transcription
                        })
                    else:
                        print("Result was empty or a hallucination. Discarding.")
                        await websocket.send_json({"status": "listening"})
                        
                except Exception as e:
                    print(f"Transcription error: {e}")
                    await websocket.send_json({"status": "listening"})
                
    except WebSocketDisconnect:
        print("Client disconnected.")

@app.post("/summarize")
async def summarize_text(data: dict):
    text = data.get("text", "")
    if len(text.split()) < 20:
        return {"summary": "Not enough text to summarize yet. Please speak more."}
    
    inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
    summary_ids = summary_model.generate(
        inputs["input_ids"], 
        max_length=130, 
        min_length=30, 
        length_penalty=2.0, 
        num_beams=4, 
        early_stopping=True
    )
    summary_text = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return {"summary": summary_text}

@app.post("/export/docx")
async def export_docx(data: dict):
    doc = Document()
    doc.add_heading('Meeting Notes', 0)
    doc.add_heading('Summary', level=1)
    doc.add_paragraph(data.get("summary", ""))
    doc.add_heading('Full Transcript', level=1)
    doc.add_paragraph(data.get("transcript", ""))
    
    file_path = "meeting_notes.docx"
    doc.save(file_path)
    return FileResponse(file_path, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document", filename="Meeting_Notes.docx")

@app.post("/export/pdf")
async def export_pdf(data: dict):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Meeting Notes", ln=True, align='C')
    pdf.multi_cell(0, 10, txt=f"Summary:\n{data.get('summary', '')}")
    pdf.multi_cell(0, 10, txt=f"\nTranscript:\n{data.get('transcript', '')}")
    
    file_path = "meeting_notes.pdf"
    pdf.output(file_path)
    return FileResponse(file_path, media_type="application/pdf", filename="Meeting_Notes.pdf")

if __name__ == "__main__":
    
    uvicorn.run(app, host="0.0.0.0", port=8001)