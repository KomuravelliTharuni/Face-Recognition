from opencv.fr import FR
from opencv.fr.persons.schemas import PersonBase
from opencv.fr.search.schemas import SearchRequest
from pathlib import Path
import cv2
import numpy as np
import gradio as gr
import uuid
import os

# Initialize SDK
sdk = FR(
    backend_url="https://sg.opencv.fr",
    developer_key="8Drzl0FMDAyMDMzZDgtYzg3MC00MDI1LTg3MWMtNDI1OGQzMjM2MmE1"
)

def match_faces(reference_image, search_image):
    if reference_image is None or search_image is None:
        return "❌ Invalid image(s)", np.zeros((100, 400, 3), dtype=np.uint8)

    # Save temporary files
    ref_path = f"temp_ref_{uuid.uuid4().hex}.jpg"
    search_path = f"temp_search_{uuid.uuid4().hex}.jpg"
    cv2.imwrite(ref_path, cv2.cvtColor(reference_image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(search_path, cv2.cvtColor(search_image, cv2.COLOR_RGB2BGR))

    # Upload person image
    person = PersonBase(images=[ref_path], name="Tharuni")
    sdk.persons.create(person)

    # Perform search
    search_request = SearchRequest([search_path])
    result = sdk.search.search(search_request)

    # Resize for visual output
    height = 400
    ref_img = cv2.resize(reference_image, (int(reference_image.shape[1] * height / reference_image.shape[0]), height))
    search_img = cv2.resize(search_image, (int(search_image.shape[1] * height / search_image.shape[0]), height))
    combined = np.hstack((ref_img, search_img))

    # Evaluate result
    if result and result[0].score >= 0.5:
        score = result[0].score
        match_text = f"✅ MATCHED (Score: {score:.2f})"
    else:
        match_text = "❌ NOT MATCHED"

    # Clean up temp files
    try:
        os.remove(ref_path)
        os.remove(search_path)
    except:
        pass

    return match_text, combined

# Build Gradio interface
interface = gr.Interface(
    fn=match_faces,
    inputs=[
        gr.Image(type="numpy", label="Reference Image"),
        gr.Image(type="numpy", label="Search Image")
    ],
    outputs=[
        gr.Textbox(label="Match Result"),
        gr.Image(type="numpy", label="Combined Image")
    ],
    title="🔍 OpenCV Face Recognition",
    description="Upload two face images to check if they match using OpenCV Face Recognition."
)

if __name__ == "__main__":
    interface.launch()
