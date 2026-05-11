import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications
from sklearn.metrics import accuracy_score, confusion_matrix
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

batch_size = 32
learning_rate = 0.005
num_epochs = 100
num_classes = 1

def create_model(num_classes):
    base_model = applications.ResNet50(weights="imagenet", include_top=False, input_shape=(64, 64, 3))
    base_model.trainable = True

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="sigmoid")
    ])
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

    h5_path = f'/home/tg1/models/ResNet50_original_model_n={cnt}.h5'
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

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('xgb', xgb.XGBClassifier(objective='binary:logistic', nthread=4, scale_pos_weight=1, seed=27, **param_grid))
    ])

    xgb_model = pipeline.fit(train_features, train_labels)
    train_features, train_labels = extract_features(model, train_dataset)
    test_features, test_labels = extract_features(model, test_dataset)

    accuracy, TN, FP, FN, TP = evaluate(xgb_model, test_features, test_labels)
    print(f"n = {cnt}: {accuracy:.4f} {TP / (TP + FN):.4f} {TN / (TN + FP):.4f} {TP} {TN} {FP} {FN}")

    f = open(f'/home/tg1/results/ResNet50_xgb_results_n={cnt}_Test1.txt', 'w')
    f.write(f"{accuracy:.4f} {TP/(TP+FN)} {TN/(TN+FP)} {TP} {TN} {FP} {FN}")
    f.close()

    test_dataset_2 = load_dataset(f'/home/tg1/dataset/data(n={cnt})/Test2', batch_size=batch_size)
    test_features_2, test_labels_2 = extract_features(model, test_dataset_2)
    accuracy_2, TN_2, FP_2, FN_2, TP_2 = evaluate(xgb_model, test_features_2, test_labels_2)
    print(f"n = {cnt}: Test Accuracy with xgb: {accuracy_2:.4f}, TP_rate: {TP_2 / (TP_2 + FN_2)}, TN_rate: {TN_2 / (TN_2 + FP_2)}, TP:{TP_2}, TN:{TN_2}, FP:{FP_2}, FN:{FN_2}" )

    f = open(f'/home/tg1/results/ResNet50_xgb_results_n={cnt}_Test2.txt', 'w')
    f.write(f"{accuracy_2:.4f} {TP_2/(TP_2+FN_2)} {TN_2/(TN_2+FP_2)} {TP_2} {TN_2} {FP_2} {FN_2}")
    f.close()

    joblib.dump(xgb_model, f'/home/tg1/models/ResNet50_xgb_model_n={cnt}.pkl')
