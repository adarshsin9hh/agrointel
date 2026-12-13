"""Gradio user interface for AgroIntel AI."""
import os

import gradio as gr
import plotly.express as px

from .data import CROP_TO_CODE
from .diagnostics import assess_environment
from .model import train_demo_model

MODEL, DATASET = train_demo_model()

CSS = """
.gradio-container {max-width: 1180px !important; margin: auto !important;}
#hero {padding: 28px 12px 18px; text-align: center;}
#hero h1 {font-size: clamp(2.2rem, 5vw, 3.7rem); font-weight: 850; margin: 0;}
#hero p {color: #8b9a91; letter-spacing: .16em; text-transform: uppercase;}
.note {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 14px;}
"""

def dashboard_figures():
    distribution = px.pie(
        DATASET, names="Label", title="Synthetic demonstration label distribution",
        hole=0.55
    )
    climate = px.scatter(
        DATASET, x="Temperature", y="Humidity", color="Label",
        title="Synthetic temperature and humidity patterns"
    )
    return distribution, climate


def run_diagnosis(crop, temperature, humidity, moisture):
    try:
        result = assess_environment(MODEL, crop, temperature, humidity, moisture)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    summary = (
        f"### Experimental prediction: {result['prediction']}\n"
        f"- **Environmental risk heuristic:** {result['risk']}\n"
        f"- **Climate flag:** {result['climate']}\n"
        f"- **Model confidence on synthetic data:** {result['confidence']:.1f}%\n\n"
        f"> {result['notice']}"
    )
    return result["prediction"], result["risk"], f"{result['confidence']:.1f}%", summary


def inspect_leaf_image(image_path):
    if not image_path:
        return "Upload a leaf image to continue."
    return (
        "### Image received\n"
        "The file has been uploaded to the interface, but this repository does not yet "
        "include a trained computer-vision model. No disease prediction has been made.\n\n"
        "To enable genuine image diagnosis, integrate and evaluate a crop-specific image "
        "classifier using properly licensed, labelled field images."
    )


def build_app():
    with gr.Blocks(title="AgroIntel AI", theme=gr.themes.Soft(), css=CSS) as demo:
        gr.HTML(
            "<div id='hero'><h1>🌱 AgroIntel AI</h1>"
            "<p>Agricultural decision-support prototype</p></div>"
        )
        gr.Markdown(
            "> **Research/demo prototype:** the environmental classifier uses synthetic data. "
            "The leaf-image tab does not perform AI image recognition."
        )

        with gr.Tabs():
            with gr.Tab("Dashboard"):
                gr.Markdown("## Dataset overview")
                gr.Markdown(
                    f"**{len(DATASET):,}** generated demonstration records · "
                    f"**{DATASET['Label'].nunique()}** synthetic labels · "
                    f"**{DATASET['Crop_Type'].nunique()}** crop categories"
                )
                chart_a, chart_b = dashboard_figures()
                with gr.Row():
                    gr.Plot(chart_a)
                    gr.Plot(chart_b)

            with gr.Tab("Environmental diagnosis"):
                gr.Markdown("## Explore environmental conditions")
                gr.Markdown(
                    "Select a supported crop and enter environmental readings. "
                    "The result is an experimental estimate, not a confirmed diagnosis."
                )
                with gr.Row():
                    with gr.Column():
                        crop = gr.Dropdown(
                            choices=list(CROP_TO_CODE), value="Tomato",
                            label="Crop type"
                        )
                        temperature = gr.Slider(10, 50, value=25, step=0.5, label="Temperature (°C)")
                        humidity = gr.Slider(0, 100, value=70, step=1, label="Humidity (%)")
                        moisture = gr.Slider(0, 100, value=40, step=1, label="Soil moisture (%)")
                        submit = gr.Button("Run experimental analysis", variant="primary")
                    with gr.Column():
                        predicted = gr.Textbox(label="Model output", interactive=False)
                        risk = gr.Textbox(label="Environmental risk heuristic", interactive=False)
                        confidence = gr.Textbox(label="Model confidence (synthetic data)", interactive=False)
                        summary = gr.Markdown()
                submit.click(
                    run_diagnosis,
                    inputs=[crop, temperature, humidity, moisture],
                    outputs=[predicted, risk, confidence, summary],
                )

            with gr.Tab("Leaf image upload"):
                gr.Markdown("## Leaf image interface")
                gr.Markdown(
                    "Upload an image to verify the interface. Image-based disease recognition "
                    "is not implemented in this prototype."
                )
                image = gr.Image(type="filepath", label="Upload leaf image")
                image_button = gr.Button("Check image integration status")
                image_result = gr.Markdown()
                image_button.click(inspect_leaf_image, inputs=image, outputs=image_result)

            with gr.Tab("About"):
                gr.Markdown(
                    "## Project architecture\n"
                    "1. **Data layer:** deterministic synthetic dataset generation.\n"
                    "2. **Model layer:** Random Forest training with a shared crop encoding map.\n"
                    "3. **Diagnostic layer:** input validation, prediction, and transparent risk heuristic.\n"
                    "4. **Presentation layer:** Gradio interface and Plotly charts.\n\n"
                    "## Technology\n"
                    "Python · Gradio · pandas · NumPy · scikit-learn · Plotly\n\n"
                    "See `docs/MODEL_CARD.md` and the repository README for limitations and setup."
                )
    return demo


def launch():
    share = os.getenv("AGROINTEL_SHARE", "false").strip().lower() in {"1", "true", "yes"}
    build_app().launch(server_name="0.0.0.0", share=share)


if __name__ == "__main__":
    launch()
