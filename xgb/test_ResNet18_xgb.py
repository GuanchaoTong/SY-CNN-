import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, Input
from sklearn.metrics import accuracy_score, confusion_matrix
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

batch_size = 32
learning_rate = 0.005
num_epochs = 100
num_classes = 1

def residual_block(x, filters, downsample=False):
    stride = 2 if downsample else 1
    shortcut = x

    x = layers.Conv2D(filters, (3, 3), strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(filters, (3, 3), strides=1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    if downsample:
        shortcut = layers.Conv2D(filters, (1, 1), strides=2, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x

def create_model(num_classes, input_shape=(64, 64, 3)):
    inputs = Input(shape=input_shape)

    x = layers.Conv2D(64, (7, 7), strides=2, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((3, 3), strides=2, padding="same")(x)

    x = residual_block(x, 64)
    x = residual_block(x, 64)

    x = residual_block(x, 128, downsample=True)
    x = residual_block(x, 128)

    x = residual_block(x, 256, downsample=True)
    x = residual_block(x, 256)

    x = residual_block(x, 512, downsample=True)
    x = residual_block(x, 512)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    return model

def extract_features(model, dataset):
    features = []
    labels = []
    for images, label in dataset:
        feature_batch = model.predict(images)
        features.append(feature_batch)
        labels.extend(label)
    return np.concatenate(features), np.array(labels)

def evaluate(model, features, labels):
    predictions = model.predict(features)
    accuracy = accuracy_score(labels, predictions)
    TN, FP, FN, TP = confusion_matrix(labels, predictions).ravel()
    return accuracy, TN, FP, FN, TP

def load_cnn_model(h5_path, num_classes):
    model = create_model(num_classes)
    model.load_weights(h5_path)
    model.trainable = False
    return model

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
    test_dataset = load_dataset(f'/home/tg1/dataset/data(n={cnt})/Test1', batch_size=batch_size)

    h5_path = f'/home/tg1/models/ResNet18_original_model_n={cnt}.h5'
    model = load_cnn_model(h5_path, num_classes)

    model.trainable = False
    train_features, train_labels = extract_features(model, train_dataset)
    test_features, test_labels = extract_features(model, test_dataset)

    param_grid = {
        'learning_rate': 0.005,
        'n_estimators': 400,
        'max_depth': 4,
        'min_child_weight': 5,
        'gamma': 0.6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1,
        'tree_method': 'gpu_hist'
    }
    xgb_model = xgb.XGBClassifier(objective='binary:logistic', nthread=4, scale_pos_weight=1, seed=27, **param_grid)

    xgb_model.fit(train_features, train_labels)

    accuracy, TN, FP, FN, TP = evaluate(xgb_model, test_features, test_labels)
    print(f"n = {cnt}: {accuracy:.4f} {TP / (TP + FN):.4f} {TN / (TN + FP):.4f} {TP} {TN} {FP} {FN}")

    f = open(f'/home/tg1/results/ResNet18_xgb_results_n={cnt}_Test1.txt', 'w')
    f.write(f"{accuracy:.4f} {TP/(TP+FN)} {TN/(TN+FP)} {TP} {TN} {FP} {FN}")
    f.close()

    test_dataset_2 = load_dataset(f'/home/tg1/dataset/data(n={cnt})/Test2', batch_size=batch_size)
    test_features_2, test_labels_2 = extract_features(model, test_dataset_2)
    accuracy_2, TN_2, FP_2, FN_2, TP_2 = evaluate(xgb_model, test_features_2, test_labels_2)
    print(f"n = {cnt}: Test Accuracy with xgb: {accuracy_2:.4f}, TP_rate: {TP_2 / (TP_2 + FN_2)}, TN_rate: {TN_2 / (TN_2 + FP_2)}, TP:{TP_2}, TN:{TN_2}, FP:{FP_2}, FN:{FN_2}" )

    f = open(f'/home/tg1/results/ResNet18_xgb_results_n={cnt}_Test2.txt', 'w')
    f.write(f"{accuracy_2:.4f} {TP_2/(TP_2+FN_2)} {TN_2/(TN_2+FP_2)} {TP_2} {TN_2} {FP_2} {FN_2}")
    f.close()

    joblib.dump(xgb_model, f'/home/tg1/models/ResNet18_xgb_model_n={cnt}.pkl')
