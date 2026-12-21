# Inference

[English](#inference) · [Türkçe](#türkçe) · [Español](#español) · [Русский](#русский) · [中文](#中文) · [日本語](#日本語)

The engine that runs language models inside Cascade, written in Rust with no other inference runtime underneath. It
reads GGUF files and Hugging Face checkpoints, tokenizes with the vocabulary in the file, runs the forward pass and
samples tokens, on:

The full description is in [engine/README.md](engine/README.md). The source is the documentation: every file starts with a comment that says what it does.

## Programs and downloads

- `inference`: runs a model from the command line.

Built for Windows, macOS, Linux, FreeBSD, NetBSD and OpenBSD. Releases: <https://github.com/washedbucket/Cascade-Engine/releases>. Website: <https://cascade-rs.com>.

License: BSD 3-Clause, see [LICENSE.md](LICENSE.md).

## Reach and the adapter

`reach/` lets a model read past the context it was trained on, without retraining. `train/` is the Cascade fine-tuning adapter, which merges back into the model exactly.

---

## Türkçe

### Çıkarım

Cascade içinde dil modellerini çalıştıran motor. Altta başka bir çıkarım çalışma zamanı kullanmadan Rust ile yazılmıştır. GGUF dosyalarını ve Hugging Face kontrol noktalarını okur, belirteçleri dosyadaki kelime dağarcığıyla ayırır, ileri geçişi çalıştırır ve belirteçleri şunlar üzerinde örnekler:

Tam açıklama [engine/README.md](engine/README.md) dosyasındadır. Kaynak kod belgelendirmedir: her dosya ne yaptığını anlatan bir yorumla başlar.

### Programlar ve indirmeler

- `inference`: bir modeli komut satırından çalıştırır.

Windows, macOS, Linux, FreeBSD, NetBSD ve OpenBSD için derlenir. Sürümler: <https://github.com/washedbucket/Cascade-Engine/releases>. Web sitesi: <https://cascade-rs.com>.

Lisans: BSD 3-Clause, bkz. [LICENSE.md](LICENSE.md).

### Erişim ve adaptör

`reach/`, bir modelin eğitildiği bağlamın ötesini yeniden eğitmeden okumasını sağlar. `train/`, modele tam olarak geri birleşen Cascade ince ayar adaptörüdür.

---

## Español

### Inferencia

El motor que ejecuta modelos de lenguaje dentro de Cascade, escrito en Rust sin ningún otro entorno de inferencia por debajo. Lee archivos GGUF y puntos de control de Hugging Face, tokeniza con el vocabulario del archivo, ejecuta el paso hacia adelante y muestrea tokens en:

La descripción completa está en [engine/README.md](engine/README.md). El código fuente es la documentación: cada archivo empieza con un comentario que explica lo que hace.

### Programas y descargas

- `inference`: ejecuta un modelo desde la línea de comandos.

Compilado para Windows, macOS, Linux, FreeBSD, NetBSD y OpenBSD. Versiones: <https://github.com/washedbucket/Cascade-Engine/releases>. Sitio web: <https://cascade-rs.com>.

Licencia: BSD 3-Clause, véase [LICENSE.md](LICENSE.md).

### Alcance y adaptador

`reach/` permite que un modelo lea más allá del contexto con el que fue entrenado, sin reentrenarlo. `train/` es el adaptador de ajuste fino de Cascade, que se fusiona de nuevo con el modelo de forma exacta.

---

## Русский

### Инференс

Движок, который запускает языковые модели внутри Cascade. Написан на Rust без какой-либо другой среды инференса под капотом. Он читает файлы GGUF и контрольные точки Hugging Face, токенизирует текст словарём из файла, выполняет прямой проход и выбирает токены на:

Полное описание находится в [engine/README.md](engine/README.md). Исходный код является документацией: каждый файл начинается с комментария, который объясняет, что он делает.

### Программы и загрузки

- `inference`: запускает модель из командной строки.

Собирается для Windows, macOS, Linux, FreeBSD, NetBSD и OpenBSD. Релизы: <https://github.com/washedbucket/Cascade-Engine/releases>. Сайт: <https://cascade-rs.com>.

Лицензия: BSD 3-Clause, см. [LICENSE.md](LICENSE.md).

### Доступ к контексту и адаптер

`reach/` позволяет модели читать текст длиннее контекста, на котором её обучали, без переобучения. `train/` — адаптер тонкой настройки Cascade, который точно вливается обратно в модель.

---

## 中文

### 推理

在 Cascade 内运行语言模型的引擎，使用 Rust 编写，底层没有其他推理运行时。它读取 GGUF 文件和 Hugging Face 检查点，使用文件中的词表进行分词，执行前向计算并采样词元，运行平台包括：

完整说明见 [engine/README.md](engine/README.md)。源代码即文档：每个文件开头都有一段注释，说明该文件的用途。

### 程序与下载

- `inference`：从命令行运行模型。

支持 Windows、macOS、Linux、FreeBSD、NetBSD 和 OpenBSD。发布版本：<https://github.com/washedbucket/Cascade-Engine/releases>。网站：<https://cascade-rs.com>。

许可证：BSD 3-Clause，见 [LICENSE.md](LICENSE.md)。

### 上下文扩展与适配器

`reach/` 可以让模型在不重新训练的情况下读取超出训练上下文长度的内容。`train/` 是 Cascade 的微调适配器，可以精确地合并回模型中。

---

## 日本語

### 推論

Cascade の中で言語モデルを動かすエンジンです。Rust で書かれており、その下に別の推論ランタイムはありません。GGUF ファイルと Hugging Face のチェックポイントを読み込み、ファイル内の語彙でトークン化し、順伝播を実行してトークンをサンプリングします。対応環境は次のとおりです。

詳しい説明は [engine/README.md](engine/README.md) にあります。ソースコードがそのままドキュメントです。すべてのファイルは、そのファイルの役割を説明するコメントで始まります。

### プログラムとダウンロード

- `inference`：コマンドラインからモデルを実行します。

Windows、macOS、Linux、FreeBSD、NetBSD、OpenBSD 向けにビルドできます。リリース：<https://github.com/washedbucket/Cascade-Engine/releases>。ウェブサイト：<https://cascade-rs.com>。

ライセンス：BSD 3-Clause。詳細は [LICENSE.md](LICENSE.md) を参照してください。

### 長い文脈とアダプター

`reach/` を使うと、再学習せずにモデルが学習時の文脈長を超えて読めるようになります。`train/` は Cascade のファインチューニング用アダプターで、モデルに正確にマージし直せます。
