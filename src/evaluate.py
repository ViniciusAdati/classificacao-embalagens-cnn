import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import confusion_matrix, classification_report
from config import *

def avaliar_dataset(modelo, dataset, nomes_classes, nome_modelo, sufixo_arquivo, titulo_grafico, relatorio_file):
    y_true_list, y_pred_list = [], []
    # Itera lote a lote para manter alinhamento mesmo com shuffle=True
    for x_batch, y_batch in dataset:
        preds = modelo.predict(x_batch, verbose=0)
        y_true_list.append(y_batch.numpy())
        y_pred_list.append(np.argmax(preds, axis=1))

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)

    report = classification_report(
        y_true, y_pred, labels=range(len(nomes_classes)), target_names=nomes_classes, zero_division=0
    )
    print(f"\n=== {titulo_grafico} ===\n{report}")
    relatorio_file.write(f"=== {titulo_grafico} ===\n{report}\n\n")

    cm = confusion_matrix(y_true, y_pred, labels=range(len(nomes_classes)))
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=nomes_classes, yticklabels=nomes_classes)
    plt.title(titulo_grafico)
    plt.ylabel('Classe Real')
    plt.xlabel('Classe Predita')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"matriz_{sufixo_arquivo}_{nome_modelo}.png"))
    plt.close()

def executar_avaliacao():
    # Carrega o split de validação (20% do Kaggle - peso estatístico)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR, validation_split=0.2, subset="validation", seed=123,
        image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False
    )
    # Carrega as 12 fotos próprias
    teste_real_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False
    )
    nomes_classes = val_ds.class_names

    caminho_txt = os.path.join(RESULTS_DIR, "metricas_relatorio.txt")
    with open(caminho_txt, "w", encoding="utf-8") as f:
        for nome_modelo in ["modelo_sem_aug", "modelo_com_aug"]:
            modelo = tf.keras.models.load_model(os.path.join(MODEL_DIR, f"{nome_modelo}.keras"))
            
            avaliar_dataset(modelo, val_ds, nomes_classes, nome_modelo, "validacao", f"Validação Dataset - {nome_modelo}", f)
            avaliar_dataset(modelo, teste_real_ds, nomes_classes, nome_modelo, "fotos_reais", f"Fotos Reais (12 imgs) - {nome_modelo}", f)

    print(f"Todas as matrizes e métricas foram salvas em: {RESULTS_DIR}")

if __name__ == "__main__":
    executar_avaliacao()