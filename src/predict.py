import numpy as np
from PIL import Image
from tensorflow import keras


class DigitPredictor:
    def __init__(self, model_path):
        self.model = keras.models.load_model(model_path)

    def preprocess_image(self, image_path):
        image = Image.open(image_path).convert("L")
        image = image.resize((28, 28))
        image_array = np.array(image)

        if image_array.mean() > 127:
            image_array = 255 - image_array

        image_array = image_array / 255.0
        image_array = image_array.reshape(1, 28, 28, 1)
        return image_array

    def predict(self, image_path):
        processed_image = self.preprocess_image(image_path)
        predictions = self.model.predict(processed_image)
        predicted_digit = int(np.argmax(predictions))
        confidence = float(np.max(predictions))
        return predicted_digit, confidence

if __name__ == "__main__":
    predictor = DigitPredictor("../models/digit_recognizer_cnn.keras")
    digit, confidence = predictor.predict("../data/raw/sample_digit.png")
    print(f"Predicted digit: {digit}")
    print(f"Confidence: {confidence:.2%}")