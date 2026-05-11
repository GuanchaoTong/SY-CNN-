import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, confusion_matrix
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

def set_seed(seed):
    tf.random.set_seed(seed)
    np.random.seed(seed)

set_seed(42)


batch_size = 32
learning_rate = 0.0001
num_epochs = 100
num_classes = 1

train_datagen = ImageDataGenerator(rescale=1. / 255)
test_datagen = ImageDataGenerator(rescale=1. / 255)

def create_model(num_classes, input_shape=(64, 64, 3)):
    model = models.Sequential([
        layers.Conv2D(64, (3, 3), padding='same', activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2), strides=2),

        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2), strides=2),

        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2), strides=2),

        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2), strides=2),

        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2), strides=2),

        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.6),
        layers.Dense(num_classes, activation='sigmoid')
    ])
    return model

def evaluate(model, dataloader):
    all_labels = []
    all_preds = []
    all_probs = []
    for inputs, labels in dataloader:
        outputs = model.predict_on_batch(inputs)
        preds = (outputs > 0.5).astype("int32").flatten()
        all_labels.extend(labels)
        all_preds.extend(preds)
        all_probs.extend(outputs.flatten())

    accuracy = accuracy_score(all_labels, all_preds)
    TN, FP, FN, TP = confusion_matrix(all_labels, all_preds).ravel()

    return accuracy, TN, FP, FN, TP

def train(model, dataloader, val_data, num_epochs):
    model.compile(optimizer=optimizers.Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    history = model.fit(dataloader, epochs=num_epochs, validation_data=val_data)
    return history

for cnt in [0, 0.5, 1, 2, 3, 4, 5]:
    print(f'n = {cnt}')


    def load_dataset(path, batch_size=32):
        dataset = tf.keras.preprocessing.image_dataset_from_directory(
            path,
            image_size=(64, 64),
            batch_size=batch_size,
            label_mode='binary'
        )
        dataset = dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
        return dataset

    train_dataset = load_dataset(f'/home/tg1/dataset/data(n={cnt})/Train', batch_size=batch_size)
    validation_dataset = load_dataset(f'/home/tg1/dataset/data(n={cnt})/Validation', batch_size=batch_size)
    test_dataset_1 = load_dataset(f'/home/tg1/dataset/data(n={cnt})/Test1', batch_size=batch_size)

    model = create_model(num_classes=num_classes)

    history = train(model, train_dataset, validation_dataset, num_epochs)

    accuracy, TN, FP, FN, TP = evaluate(model, test_dataset_1)
    print(f"Test Accuracy: {accuracy:.4f}, TP_rate:{TP/(TP+FN)}, TN_rate:{TN/(TN+FP)} TP: {TP}, TN: {TN}, FP: {FP}, FN: {FN}")

    f = open(f'/home/tg1/results/VGG11_original_results_n={cnt}_Test1.txt', 'w')
    f.write(f"{accuracy:.4f} {TP/(TP+FN)} {TN/(TN+FP)} {TP} {TN} {FP} {FN}")
    f.close()

    test_dataset_2 = load_dataset(f'/home/tg1/dataset/data(n={cnt})/Test2', batch_size=batch_size)
    accuracy_2, TN_2, FP_2, FN_2, TP_2 = evaluate(model, test_dataset_2)
    print(f"Test Accuracy: {accuracy_2:.4f}, TP_rate:{TP_2/(TP_2+FN_2)}, TN_rate:{TN_2/(TN_2+FP_2)} TP: {TP_2}, TN: {TN_2}, FP: {FP_2}, FN: {FN_2}")

    f = open(f'/home/tg1/results/VGG11_original_results_n={cnt}_Test2.txt', 'w')
    f.write(f"{accuracy_2:.4f} {TP_2/(TP_2+FN_2)} {TN_2/(TN_2+FP_2)} {TP_2} {TN_2} {FP_2} {FN_2}")
    f.close()

    model.save(f'/home/tg1/models/VGG11_original_model_n={cnt}.h5')

    results_df = pd.DataFrame(history.history)
    results_df.to_csv(f'VGG11_original_results_n={cnt}.csv', index=False)
