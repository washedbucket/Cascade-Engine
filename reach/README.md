# Reach

Reach lets a language model with rotary positions read past the context it was trained on, without retraining. The
Cascade inference engine uses it instead of YaRN whenever a model file declares no context scaling of its own.

The full description is in [reach/README.md](README.md). The source is the documentation: every file starts with a comment that says what it does.

License: BSD 3-Clause, see [LICENSE.md](../LICENSE.md).
