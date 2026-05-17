# from PIL import Image, ImageDraw
# import torch
# import gradio as gr
# import requests
# import base64
# from io import BytesIO
# import json
# from transformers import (
# Qwen2VLForConditionalGeneration,
# AutoProcessor
# )

# #=====================================================
# #STATIC PROMPTS
# #=====================================================

# SYSTEM_PROMPT = """
# Create a premium educational watercolor infographic illustration with cinematic scientific storytelling.

# The artwork should feel like a museum-quality educational visual with elegant watercolor textures, soft pastel colors, atmospheric lighting, clean semantic composition, and highly explorable educational regions.

# Maintain strong visual hierarchy, recursive drill-down potential, and refined infographic aesthetics.
# """

# NEGATIVE_PROMPT = """
# photorealistic,
# anime,
# cartoon,
# messy composition,
# oversaturated colors,
# 3d render,
# game art,
# blurry
# """

# #=====================================================
# #IMAGE MODEL
# #=====================================================

# #=====================================================

# # OLLAMA IMAGE MODEL

# #=====================================================

# OLLAMA_URL = "http://localhost:11434/api/generate"

# IMAGE_MODEL = "x/flux2-klein:4b-bf16"

# #====================================================
# #VISION MODEL
# #=====================================================

# VISION_MODEL = "Qwen/Qwen2-VL-2B-Instruct"

# vision_model = Qwen2VLForConditionalGeneration.from_pretrained(
# VISION_MODEL,
# torch_dtype=torch.float16,
# device_map="auto"
# )

# processor = AutoProcessor.from_pretrained(VISION_MODEL)

# #=====================================================
# #GENERATE IMAGE
# #=====================================================

# # def generate_image(subject, drill_context=""):

# #     final_prompt = f"""
# #         {SYSTEM_PROMPT},
# #         {subject},
# #         {drill_context}
# #         """

    
# #     image = pipe(
# #         prompt=final_prompt,
# #         guidance_scale=2.5,
# #         num_inference_steps=6,
# #         width=512,
# #         height=512,
# #     ).images[0]

# #     return image

# def generate_image(subject, drill_context=""):


#     final_prompt = f"""
#     {SYSTEM_PROMPT}

#     SEMANTIC CONTEXT:
#     {subject}

#     DRILL CONTEXT:
#     {drill_context}
#     """

#     payload = {
#         "model": IMAGE_MODEL,
#         "prompt": final_prompt,
#         "stream": False
#     }

#     response = requests.post(
#         OLLAMA_URL,
#         json=payload
#     )

#     data = response.json()

#     print("Ollama Response:", data)
    
#     # TODO: Parse image from Ollama response
#     # Check the actual response structure and decode accordingly
#     try:
#         # Attempt to get image from response
#         if "image" in data:
#             image_base64 = data["image"]
#         elif "images" in data:
#             image_base64 = data["images"][0]
#         else:
#             print("No image found in response. Keys:", data.keys())
#             return None
        
#         image_bytes = base64.b64decode(image_base64)
#         image = Image.open(BytesIO(image_bytes))
#         return image
#     except Exception as e:
#         print(f"Error decoding image: {e}")
#         return None

# ##=====================================================
# #CLICK HANDLER
# #====================================================

# def handle_click(image, evt: gr.SelectData):

#     x = evt.index[0]
#     y = evt.index[1]

#     image_copy = image.copy()

#     draw = ImageDraw.Draw(image_copy)

#     radius = 20

#     draw.ellipse(
#         (x-radius, y-radius, x+radius, y+radius),
#         outline="red",
#         width=6
#     )

#     draw.ellipse(
#         (x-5, y-5, x+5, y+5),
#         fill="red"
#     )

# # =================================================
# # VISION MODEL PROMPT
# # =================================================

#     VISION_PROMPT = """
# You are analyzing an educational recursive drilldown image.

# The image contains a red marker showing where the user clicked.

# Your job:

# 1. Understand the GLOBAL educational context of the full image
# 2. Understand the LOCAL clicked region indicated by the red marker
# 3. Generate:

#    * semantic_prompt = global educational context
#    * drill_context = detailed recursive focus for clicked region

# Return ONLY valid JSON.

# FORMAT:
# {
# "semantic_prompt": "",
# "drill_context": "",
# "clicked_object": "",
# "visual_elements": []
# }
# """

#     messages = [
#         {
#             "role": "user",
#             "content": [
#                 {
#                     "type": "image",
#                     "image": image_copy
#                 },
#                 {
#                     "type": "text",
#                     "text": VISION_PROMPT
#                 }
#             ]
#         }
#     ]

#     text = processor.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True
#     )

#     inputs = processor(
#         text=[text],
#         images=[image_copy],
#         return_tensors="pt"
#     ).to(vision_model.device)

#     generated_ids = vision_model.generate(
#         **inputs,
#         max_new_tokens=300
#     )

#     output_text = processor.batch_decode(
#         generated_ids,
#         skip_special_tokens=True
#     )[0]

#     # =================================================
#     # SIMPLE PARSING
#     # =================================================

#     # semantic_prompt = output_text
#     try:
#         json_start = output_text.find("{")
#         json_end = output_text.rfind("}") + 1


#         clean_json = output_text[json_start:json_end]

#         parsed = json.loads(clean_json)

#         semantic_prompt = parsed.get("semantic_prompt", "")

#         drill_context = parsed.get("drill_context", "")

#     except Exception as e:


#         semantic_prompt = "educational scientific illustration"

#         drill_context = "recursive educational drilldown"



#     # =================================================
#     # GENERATE CHILD IMAGE
#     # =================================================

#     child_image = generate_image(
#         semantic_prompt,
#         drill_context
#     )

#     return image_copy, output_text, child_image
#     #=====================================================
#     #UI
#     #=====================================================

# with gr.Blocks() as demo:

#     gr.Markdown("# Recursive Drilldown AI")

#     subject_input = gr.Textbox(
#         label="Enter Topic",
#         value="What is Volcano"
#     )

#     generate_btn = gr.Button("Generate Parent Image")

#     parent_image = gr.Image(
#         label="Parent Image",
#         type="pil"
#     )

#     marked_image = gr.Image(
#         label="Marked Image",
#         type="pil"
#     )

#     vision_output = gr.Textbox(
#         label="Vision Model Output",
#         lines=12
#     )

#     child_image = gr.Image(
#         label="Child Drilldown Image",
#         type="pil"
#     )

#     generate_btn.click(
#         fn=generate_image,
#         inputs=subject_input,
#         outputs=parent_image
#     )

#     parent_image.select(
#         fn=handle_click,
#         inputs=parent_image,
#         outputs=[
#             marked_image,
#             vision_output,
#             child_image
#         ]
#     )
# demo.launch()

from PIL import Image, ImageDraw
import torch
import gradio as gr
import json

from diffusers import AutoPipelineForText2Image

from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor
)

# =====================================================
# STATIC PROMPTS
# =====================================================

SYSTEM_PROMPT = """
watercolor educational infographic,
cinematic scientific illustration,
soft pastel palette,
museum-quality educational artwork,
clean semantic composition,
recursive drilldown friendly,
scientific storytelling,
atmospheric lighting
"""

NEGATIVE_PROMPT = """
photorealistic,
blurry,
3d render,
anime,
cartoon,
game art,
chaotic composition,
oversaturated,
random text,
gibberish typography
"""

# =====================================================
# IMAGE MODEL
# =====================================================

IMAGE_MODEL = "stabilityai/sdxl-turbo"

pipe = AutoPipelineForText2Image.from_pretrained(
    IMAGE_MODEL,
    torch_dtype=torch.float16,
    variant="fp16"
)

pipe.enable_model_cpu_offload()

# =====================================================
# VISION MODEL
# =====================================================

VISION_MODEL = "Qwen/Qwen2-VL-2B-Instruct"

vision_model = Qwen2VLForConditionalGeneration.from_pretrained(
    VISION_MODEL,
    torch_dtype=torch.float16,
    device_map="auto"
)

processor = AutoProcessor.from_pretrained(VISION_MODEL)

# =====================================================
# IMAGE GENERATION
# =====================================================

def generate_image(semantic_prompt, drill_context=""):

    final_prompt = f"""
    {SYSTEM_PROMPT}

    GLOBAL CONTEXT:
    {semantic_prompt}

    LOCAL DRILLDOWN:
    {drill_context}
    """

    image = pipe(
        prompt=final_prompt,
        negative_prompt=NEGATIVE_PROMPT,
        guidance_scale=2.5,
        num_inference_steps=6,
        width=512,
        height=512,
    ).images[0]

    return image

# =====================================================
# CROP AROUND CLICK
# =====================================================

def crop_region(image, x, y, crop_size=180):

    width, height = image.size

    left = max(0, x - crop_size)
    top = max(0, y - crop_size)
    right = min(width, x + crop_size)
    bottom = min(height, y + crop_size)

    cropped = image.crop((left, top, right, bottom))

    return cropped

# =====================================================
# CLICK HANDLER
# =====================================================

def handle_click(image, evt: gr.SelectData):

    x = evt.index[0]
    y = evt.index[1]

    # ---------------------------------
    # RED MARKER
    # ---------------------------------

    image_copy = image.copy()

    draw = ImageDraw.Draw(image_copy)

    radius = 20

    draw.ellipse(
        (x-radius, y-radius, x+radius, y+radius),
        outline="red",
        width=6
    )

    draw.ellipse(
        (x-5, y-5, x+5, y+5),
        fill="red"
    )

    # ---------------------------------
    # LOCAL CROP
    # ---------------------------------

    crop_image = crop_region(image, x, y)

    # ---------------------------------
    # VISION PROMPT
    # ---------------------------------

    VISION_PROMPT = """
You are analyzing a recursive visual exploration system.

You are given:
1. Full parent image
2. Zoomed crop image around clicked region

Your tasks:

1. Understand GLOBAL semantic context from parent image
2. Understand LOCAL recursive focus from crop image
3. Preserve parent-world continuity
4. Generate recursive drilldown direction

Return ONLY valid JSON.

FORMAT:
{
    "semantic_prompt": "",
    "drill_context": "",
    "clicked_object": "",
    "visual_continuity_notes": ""
}
"""

    # ---------------------------------
    # SEND BOTH IMAGES
    # ---------------------------------

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_copy
                },
                {
                    "type": "image",
                    "image": crop_image
                },
                {
                    "type": "text",
                    "text": VISION_PROMPT
                }
            ]
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[image_copy, crop_image],
        return_tensors="pt"
    ).to(vision_model.device)

    generated_ids = vision_model.generate(
        **inputs,
        max_new_tokens=300
    )

    output_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    # ---------------------------------
    # JSON PARSING
    # ---------------------------------

    try:

        json_start = output_text.find("{")
        json_end = output_text.rfind("}") + 1

        clean_json = output_text[json_start:json_end]

        parsed = json.loads(clean_json)

        semantic_prompt = parsed.get(
            "semantic_prompt",
            "educational illustration"
        )

        drill_context = parsed.get(
            "drill_context",
            "detailed recursive exploration"
        )

    except:

        semantic_prompt = "educational illustration"

        drill_context = "recursive detailed exploration"

    # ---------------------------------
    # CHILD IMAGE GENERATION
    # ---------------------------------

    child_image = generate_image(
        semantic_prompt,
        drill_context
    )

    return (
        image_copy,
        crop_image,
        output_text,
        child_image
    )

# =====================================================
# UI
# =====================================================

with gr.Blocks() as demo:

    gr.Markdown("# Recursive Semantic Drilldown AI")

    subject_input = gr.Textbox(
        label="Enter Topic",
        value="What is Volcano"
    )

    generate_btn = gr.Button("Generate Parent Image")

    parent_image = gr.Image(
        label="Parent Image",
        type="pil"
    )

    marked_image = gr.Image(
        label="Marked Image",
        type="pil"
    )

    crop_output = gr.Image(
        label="Local Crop Around Click",
        type="pil"
    )

    vision_output = gr.Textbox(
        label="Vision Model Structured Output",
        lines=18
    )

    child_image = gr.Image(
        label="Recursive Child Image",
        type="pil"
    )

    # ---------------------------------
    # PARENT IMAGE
    # ---------------------------------

    generate_btn.click(
        fn=generate_image,
        inputs=subject_input,
        outputs=parent_image
    )

    # ---------------------------------
    # CLICK RECURSION
    # ---------------------------------

    parent_image.select(
        fn=handle_click,
        inputs=parent_image,
        outputs=[
            marked_image,
            crop_output,
            vision_output,
            child_image
        ]
    )

# =====================================================
# RUN
# =====================================================

demo.launch()