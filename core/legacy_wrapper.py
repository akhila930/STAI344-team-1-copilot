"""Legacy wrapper retained for the original baseline UI only. New RAG code uses core.wrapper."""
import requests
import time

class CappedOllamaClient:
    def __init__(self, model_name="llama3", max_calls_per_minute=5):
        self.url = "http://localhost:11434/api/generate"
        self.model = model_name
        self.call_history = []
        self.rate_limit = max_calls_per_minute

    def _check_rate_limit(self):
        # Clean up history older than 60 seconds
        current_time = time.time()
        self.call_history = [t for t in self.call_history if current_time - t < 60]
        
        if len(self.call_history) >= self.rate_limit:
            raise Exception("RateLimitError: You have exceeded your API quota. Please optimize your UI retries or implement caching.")
        
        self.call_history.append(current_time)

    def generate_stream(self, prompt, system_prompt=""):
        """Yield token events and a completed metrics event for text-only chat."""
        import json
        self._check_rate_limit()
        payload = {
            "model": self.model, "prompt": prompt, "system": system_prompt, "stream": True,
        }
        started = time.time()
        response = None
        pieces = []
        prompt_tokens = completion_tokens = None
        try:
            response = requests.post(self.url, json=payload, timeout=180, stream=True)
            response.raise_for_status()
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                if isinstance(raw_line, bytes):
                    raw_line = raw_line.decode("utf-8")
                try:
                    item = json.loads(raw_line)
                except (TypeError, ValueError):
                    yield {"event": "error", "error": "Ollama returned an invalid streaming response."}
                    return
                if item.get("error"):
                    yield {"event": "error", "error": str(item["error"])}
                    return
                token = item.get("response", "")
                if token:
                    pieces.append(token)
                    yield {"event": "token", "text": token}
                if item.get("done"):
                    prompt_tokens = item.get("prompt_eval_count")
                    completion_tokens = item.get("eval_count")
            text = "".join(pieces).strip()
            if not text:
                yield {"event": "error", "error": "Ollama stream ended without a response."}
                return
            yield {
                "event": "completed", "text": text,
                "metrics": {
                    "latency_ms": (time.time() - started) * 1000,
                    "simulated_prompt_tokens": int(prompt_tokens if prompt_tokens is not None else len(prompt.split()) * 1.3),
                    "simulated_completion_tokens": int(completion_tokens if completion_tokens is not None else len(text.split()) * 1.3),
                },
            }
        except requests.exceptions.ConnectionError:
            yield {"event": "error", "error": "Failed to connect to local Ollama. Is it running?"}
        except requests.exceptions.Timeout:
            yield {"event": "error", "error": "Ollama timed out while processing the request. Try fewer or smaller files."}
        except requests.exceptions.RequestException as exc:
            yield {"event": "error", "error": f"Ollama request failed: {exc}"}
        finally:
            if response is not None:
                response.close()

    def generate(self, prompt, system_prompt="", images=None):
        self._check_rate_limit()
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
        }
        if images:
            payload["images"] = images
        
        try:
            response = requests.post(self.url, json=payload, timeout=180)
            response.raise_for_status()
            data = response.json()
            
            # Simulated token economics
            prompt_tokens = len(prompt.split()) * 1.3
            completion_tokens = len(data.get("response", "").split()) * 1.3
            
            return {
                "text": data.get("response", ""),
                "metrics": {
                    "latency_ms": data.get("total_duration", 0) / 1_000_000,
                    "simulated_prompt_tokens": int(prompt_tokens),
                    "simulated_completion_tokens": int(completion_tokens)
                }
            }
        except requests.exceptions.ConnectionError:
            return {"error": "Failed to connect to local Ollama. Is it running?"}
        except requests.exceptions.Timeout:
            return {"error": "Ollama timed out while processing the request. Try fewer or smaller files."}
        except requests.exceptions.RequestException as exc:
            return {"error": f"Ollama request failed: {exc}"}
