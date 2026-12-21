# Contributing

[English](#contributing) · [Türkçe](#türkçe) · [Español](#español) · [Русский](#русский) · [中文](#中文) · [日本語](#日本語)

Changes are welcome from people with permission to work on this repository.

## Setting up

The repositories are checked out side by side, under these folder names:

```sh
git clone https://github.com/washedbucket/Cascade-Engine Cascade-Engine
git clone https://github.com/washedbucket/extras Libs
git clone https://github.com/washedbucket/Mediaplumber Mediaplumber
```

## Making a change

1. Work on a branch.
2. Explain why in comments next to the code: `//!` at the top of a file, `///` on an item.
3. Add or update tests with the change.
4. Update the README when what something does or how it is used changes.
5. Do not add an outside dependency. Write what is needed, or use what `Libs` already has.

## Checking it

```sh
rustfmt --edition 2024 --check $(git ls-files '*.rs')
cargo clippy --workspace
cargo test -p <crate you changed>
```

## Commits

One topic per commit, with a short first line that says what changed. Never commit tokens or keys.

## License

See [LICENSE.md](LICENSE.md). A contribution is made under the license of the folder it goes into.

## AI agents

Using AI agents is allowed. You must check the code they write and know what you are doing.

---
## Türkçe

### Katkıda bulunma

Bu depoda çalışma izni olan kişilerden gelen değişiklikler memnuniyetle karşılanır.

### Kurulum

Depolar, aşağıdaki klasör adlarıyla yan yana klonlanır:

```sh
git clone https://github.com/washedbucket/Cascade-Engine Cascade-Engine
git clone https://github.com/washedbucket/extras Libs
git clone https://github.com/washedbucket/Mediaplumber Mediaplumber
```

### Değişiklik yapmak

1. Bir dal üzerinde çalışın.
2. Nedenini kodun yanındaki yorumlarda açıklayın: dosyanın başında `//!`, bir öğenin üzerinde `///`.
3. Değişiklikle birlikte testleri ekleyin veya güncelleyin.
4. Bir şeyin ne yaptığı ya da nasıl kullanıldığı değiştiğinde README'yi güncelleyin.
5. Dışarıdan bir bağımlılık eklemeyin. Gerekeni yazın ya da `Libs` içinde zaten bulunanı kullanın.

### Kontrol etmek

```sh
rustfmt --edition 2024 --check $(git ls-files '*.rs')
cargo clippy --workspace
cargo test -p <crate you changed>
```

### Commit'ler

Her commit'te tek bir konu olsun; kısa ilk satır neyin değiştiğini söylesin. Asla token'ları veya anahtarları commit etmeyin.

### Lisans

Bkz. [LICENSE.md](LICENSE.md). Bir katkı, girdiği klasörün lisansı altında yapılır.

### Yapay zekâ ajanları

Yapay zekâ ajanları kullanmak serbesttir; ancak yazdıkları kodu kontrol etmeli ve ne yaptığınızı bilmelisiniz.

---
## Español

### Contribuir

Se agradecen los cambios de personas que tienen permiso para trabajar en este repositorio.

### Configuración

Los repositorios se clonan uno junto al otro, con estos nombres de carpeta:

```sh
git clone https://github.com/washedbucket/Cascade-Engine Cascade-Engine
git clone https://github.com/washedbucket/extras Libs
git clone https://github.com/washedbucket/Mediaplumber Mediaplumber
```

### Hacer un cambio

1. Trabaja en una rama.
2. Explica el porqué en comentarios junto al código: `//!` al principio de un archivo, `///` en un elemento.
3. Añade o actualiza las pruebas junto con el cambio.
4. Actualiza el README cuando cambie lo que hace algo o cómo se usa.
5. No añadas una dependencia externa. Escribe lo que haga falta o usa lo que ya tiene `Libs`.

### Comprobarlo

```sh
rustfmt --edition 2024 --check $(git ls-files '*.rs')
cargo clippy --workspace
cargo test -p <crate you changed>
```

### Commits

Un solo tema por commit, con una primera línea corta que diga qué cambió. Nunca hagas commit de tokens ni claves.

### Licencia

Consulta [LICENSE.md](LICENSE.md). Una contribución se hace bajo la licencia de la carpeta en la que se incluye.

### Agentes de IA

Se permite usar agentes de IA, pero debes revisar el código que escriben y saber lo que haces.

---
## Русский

### Участие в проекте

Изменения приветствуются от людей, которые имеют разрешение работать над этим репозиторием.

### Настройка

Репозитории клонируются рядом друг с другом под такими именами папок:

```sh
git clone https://github.com/washedbucket/Cascade-Engine Cascade-Engine
git clone https://github.com/washedbucket/extras Libs
git clone https://github.com/washedbucket/Mediaplumber Mediaplumber
```

### Внесение изменений

1. Работайте в ветке.
2. Объясняйте причину в комментариях рядом с кодом: `//!` в начале файла, `///` у элемента.
3. Добавляйте или обновляйте тесты вместе с изменением.
4. Обновляйте README, когда меняется то, что что-то делает, или то, как это используется.
5. Не добавляйте внешнюю зависимость. Напишите нужное или используйте то, что уже есть в `Libs`.

### Проверка

```sh
rustfmt --edition 2024 --check $(git ls-files '*.rs')
cargo clippy --workspace
cargo test -p <crate you changed>
```

### Коммиты

Одна тема на коммит, с короткой первой строкой о том, что изменилось. Никогда не коммитьте токены или ключи.

### Лицензия

См. [LICENSE.md](LICENSE.md). Вклад вносится под лицензией папки, в которую он попадает.

### ИИ-агенты

Использовать ИИ-агентов можно, но вы должны проверять написанный ими код и понимать, что делаете.

---
## 中文

### 贡献指南

欢迎有权参与本仓库工作的人提交变更。

### 环境设置

各仓库以下列文件夹名称并排检出：

```sh
git clone https://github.com/washedbucket/Cascade-Engine Cascade-Engine
git clone https://github.com/washedbucket/extras Libs
git clone https://github.com/washedbucket/Mediaplumber Mediaplumber
```

### 进行变更

1. 在分支上工作。
2. 在代码旁边的注释中说明原因：文件开头使用 `//!`，条目上使用 `///`。
3. 随变更添加或更新测试。
4. 当某项功能或用法发生变化时，更新 README。
5. 不要添加外部依赖。自行编写所需内容，或使用 `Libs` 中已有的内容。

### 检查

```sh
rustfmt --edition 2024 --check $(git ls-files '*.rs')
cargo clippy --workspace
cargo test -p <crate you changed>
```

### 提交

每个提交只包含一个主题，第一行简短说明改了什么。永远不要提交令牌或密钥。

### 许可证

参见 [LICENSE.md](LICENSE.md)。贡献内容按其所在文件夹的许可证授权。

### AI 智能体

允许使用 AI 智能体，但你必须检查它们编写的代码，并清楚自己在做什么。

---
## 日本語

### コントリビューション

このリポジトリで作業する許可を得ている方からの変更を歓迎します。

### セットアップ

リポジトリは次のフォルダ名で並べてチェックアウトします:

```sh
git clone https://github.com/washedbucket/Cascade-Engine Cascade-Engine
git clone https://github.com/washedbucket/extras Libs
git clone https://github.com/washedbucket/Mediaplumber Mediaplumber
```

### 変更を加える

1. ブランチで作業します。
2. 理由はコードの横のコメントで説明してください。ファイルの先頭では `//!`、項目には `///` を使います。
3. 変更とあわせてテストを追加または更新します。
4. 何かの機能や使い方が変わったら README を更新します。
5. 外部の依存関係を追加しないでください。必要なものは自分で書くか、`Libs` にあるものを使います。

### 確認

```sh
rustfmt --edition 2024 --check $(git ls-files '*.rs')
cargo clippy --workspace
cargo test -p <crate you changed>
```

### コミット

1コミットにつき1トピック。最初の短い行で何が変わったかを書きます。トークンやキーは決してコミットしないでください。

### ライセンス

[LICENSE.md](LICENSE.md) を参照してください。貢献は、それが置かれるフォルダのライセンスのもとで行われます。

### AIエージェント

AIエージェントの利用は自由ですが、書かれたコードを確認し、自分が何をしているか理解している必要があります。
