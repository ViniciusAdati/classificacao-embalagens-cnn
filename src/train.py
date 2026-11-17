import tensorflow as tf
import matplotlib.pyplot as plt
import os
from config import *
from build_model import criar_modelo_base, criar_modelo_com_augmentation

def carregar_dados():
    treino_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    AUTOTUNE = tf.data.AUTOTUNE
    return treino_ds.cache().prefetch(buffer_size=AUTOTUNE), val_ds.cache().prefetch(buffer_size=AUTOTUNE)

def salvar_curvas(history, nome_modelo):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Treino Accuracy')
    plt.plot(epochs_range, val_acc, label='Validação Accuracy')
    plt.title(f'Acurácia - {nome_modelo}')
    plt.xlabel('Épocas')
    plt.ylabel('Accuracy')
    plt.legend(loc='lower right')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Treino Loss')
    plt.plot(epochs_range, val_loss, label='Validação Loss')
    plt.title(f'Perda (Loss) - {nome_modelo}')
    plt.xlabel('Épocas')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')

    caminho_grafico = os.path.join(RESULTS_DIR, f"curvas_{nome_modelo}.png")
    plt.tight_layout()
    plt.savefig(caminho_grafico)
    plt.close()
    print(f"Curvas salvas em: {caminho_grafico}")

def treinar_e_salvar(modelo, nome_modelo, treino_ds, val_ds):
    print(f"\n--- Treinando {nome_modelo} ---")
    history = modelo.fit(treino_ds, validation_data=val_ds, epochs=EPOCHS)
    
    caminho_salvar = os.path.join(MODEL_DIR, f"{nome_modelo}.keras")
    modelo.save(caminho_salvar)
    salvar_curvas(history, nome_modelo)
    return history

if __name__ == "__main__":
    treino_ds, val_ds = carregar_dados()
    input_shape = IMG_SIZE + (3,)
    
    modelo_base = criar_modelo_base(input_shape, NUM_CLASSES)
    treinar_e_salvar(modelo_base, "modelo_sem_aug", treino_ds, val_ds)
    
    modelo_aug = criar_modelo_com_augmentation(input_shape, NUM_CLASSES)
    treinar_e_salvar(modelo_aug, "modelo_com_aug", treino_ds, val_ds)