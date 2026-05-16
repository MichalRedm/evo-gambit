import pytest
from unittest.mock import patch, MagicMock
from evo_gambit.llm.provider import LiteLLM
from evo_gambit.llm.base import LLMResponse


@pytest.mark.asyncio
async def test_litellm_generate_success():
    # Mock response from litellm.acompletion
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Strategy code here"
    mock_response.choices[0].finish_reason = "stop"
    mock_response.usage.model_dump.return_value = {"total_tokens": 100}

    with (
        patch("litellm.acompletion", return_value=mock_response) as mock_acompletion,
        patch("os.path.exists", return_value=False),
        patch("os.makedirs"),
        patch("builtins.open", MagicMock()),
    ):
        provider = LiteLLM(model_name="gpt-3.5-turbo")
        response = await provider.generate("Test prompt", temperature=0.5)

        assert isinstance(response, LLMResponse)
        assert response.content == "Strategy code here"
        assert response.model_name == "gpt-3.5-turbo"
        assert response.metadata["usage"] == {"total_tokens": 100}

        mock_acompletion.assert_called_once_with(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Test prompt"}],
            temperature=0.5,
        )


@pytest.mark.asyncio
async def test_litellm_generate_failure():
    with patch("litellm.acompletion", side_effect=Exception("API Error")):
        provider = LiteLLM(model_name="invalid-model")

        with pytest.raises(RuntimeError) as excinfo:
            await provider.generate("Test prompt")

        assert "LiteLLM generation failed" in str(excinfo.value)
        assert "API Error" in str(excinfo.value)
