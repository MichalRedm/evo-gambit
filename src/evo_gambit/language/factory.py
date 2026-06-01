from evo_gambit.language.base import LanguagePlugin
from evo_gambit.language.python import PythonPlugin


def get_language_plugin(language: str) -> LanguagePlugin:
    if language == "python":
        return PythonPlugin()
    elif language == "cpp":
        from evo_gambit.language.cpp import CppPlugin

        return CppPlugin()
    else:
        raise ValueError(f"Unsupported language: {language}")
