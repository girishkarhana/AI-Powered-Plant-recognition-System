import os
import requests
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from PIL import Image
import wikipediaapi 
import markdown


try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Ultralytics YOLO not installed. Install it with: pip install ultralytics")

app = Flask(__name__)


UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


PLANTNET_API_KEY = "2b10dfVxL4LoT2j5hawhD0MuDO"


MODEL_PATH = "plant-growth-stage-classifier-yolov8x-best.pt"
growth_stage_model = None

if os.path.exists(MODEL_PATH):
    try:
        if YOLO_AVAILABLE:
            growth_stage_model = YOLO(MODEL_PATH)
            print(" YOLOv8 Growth Stage Model Loaded Successfully!")
        else:
            print(" YOLO not available — skipping growth stage model loading.")
    except Exception as e:
        print(f" Failed to load YOLO model: {e}")
else:
    print(" YOLO model file not found — skipping growth stage prediction.")

class_names = ['Seedling', 'Vegetative', 'Flowering', 'Fruiting', 'Mature']


DISEASE_MODEL_PATH = "plant_disease_recog_model_pwp.keras"
plant_disease_model = None
plant_disease_labels = []

if os.path.exists(DISEASE_MODEL_PATH):
    try:
        plant_disease_model = tf.keras.models.load_model(DISEASE_MODEL_PATH)
        print(" Local Plant Disease Model Loaded Successfully!")

        plant_disease_labels = [
            'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
            'Background_without_leaves', 'Blueberry___healthy', 'Cherry___Powdery_mildew', 'Cherry___healthy',
            'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust', 'Corn___Northern_Leaf_Blight',
            'Corn___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
            'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
            'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
            'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
            'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
            'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
            'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
            'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
            'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
        ]
    except Exception as e:
        print(f" Failed to load local disease model: {e}")
else:
    print(" Local disease model not found — skipping disease detection.")


def get_wikipedia_description(scientific_name, common_name=None):
    try:
        import wikipedia
        wikipedia.set_lang("en")
        wikipedia.set_user_agent("PlantAIProject/1.0 (contact: girishkarhana@example.com)")

        summary = None
        wiki_url = None

        try:
            summary = wikipedia.summary(scientific_name, sentences=3)
            wiki_url = f"https://en.wikipedia.org/wiki/{scientific_name.replace(' ', '_')}"
        except:
            pass

        if not summary and common_name and common_name.lower() != "n/a":
            try:
                summary = wikipedia.summary(common_name, sentences=3)
                wiki_url = f"https://en.wikipedia.org/wiki/{common_name.replace(' ', '_')}"
            except:
                pass

        if not summary:
            return " No description found on Wikipedia."
        else:
            description = f"🌿 **Overview:**\n{summary}\n\n🔗 [Read more on Wikipedia]({wiki_url})"
            return markdown.markdown(description)

    except Exception as e:
        return f"Error fetching Wikipedia info: {e}"


def predict_growth_stage(image_path):
    if not growth_stage_model:
        return "Model not loaded"
    try:
        results = growth_stage_model(image_path)
        names = results[0].names
        cls_id = int(results[0].probs.top1)
        stage = names.get(cls_id, class_names[cls_id]) if isinstance(names, dict) else class_names[cls_id]
        return stage
    except Exception as e:
        return f"Prediction failed: {e}"


def detect_disease(image_path):
    if not plant_disease_model:
        return "Disease model not loaded."
    try:
        img = tf.keras.utils.load_img(image_path, target_size=(160, 160))
        img_array = tf.keras.utils.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        prediction = plant_disease_model.predict(img_array)
        predicted_label = plant_disease_labels[np.argmax(prediction)]

        if predicted_label == "Background_without_leaves":
            return "— Disease detection not available for this —"

        if "healthy" in predicted_label.lower():
            return f" Plant is healthy ({predicted_label})"
        else:
            return f" Disease detected: {predicted_label}"

    except Exception as e:
        return f"Prediction failed: {e}"


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/identify', methods=['POST'])
def identify_plant():
    if 'image' not in request.files:
        return "No file uploaded!"
    file = request.files['image']
    if file.filename == '':
        return "No selected file!"

    organ = request.form.get('organ', 'leaf')
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(image_path)


    with open(image_path, 'rb') as img:
        response = requests.post(
            'https://my-api.plantnet.org/v2/identify/all',
            params={'api-key': PLANTNET_API_KEY},
            files={'images': (file.filename, img, file.content_type)},
            data={'organs': organ}
        )

    result = response.json()

    if 'results' not in result or not result['results']:
        return render_template('result.html', image_path='/' + image_path,
                               plant_name="Unknown", common_name="Unknown", score=0,
                               family="Unknown", genus="Unknown", description="No plant identified.",
                               growth_stage="N/A", disease_status="N/A")

    best_match = result['results'][0]
    species = best_match.get('species', {})

    plant_name = species.get('scientificNameWithoutAuthor', 'Unknown')
    common_names = species.get('commonNames', [])
    common_name = common_names[0] if common_names else 'N/A'
    family = species.get('family', {}).get('scientificNameWithoutAuthor', 'Unknown')
    genus = species.get('genus', {}).get('scientificNameWithoutAuthor', 'Unknown')
    score = round(best_match.get('score', 0) * 100, 2)

    description = get_wikipedia_description(plant_name, common_name)

    growth_stage = predict_growth_stage(image_path)

    disease_status = detect_disease(image_path)

    display_image_path = '/' + image_path.replace("\\", "/")

    return render_template('result.html',
                           image_path=display_image_path,
                           plant_name=plant_name,
                           common_name=common_name,
                           score=score,
                           family=family,
                           genus=genus,
                           description=description,
                           growth_stage=growth_stage,
                           disease_status=disease_status)



if __name__ == '__main__':
    app.run(debug=True)