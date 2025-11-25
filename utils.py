from PIL import Image
import io
import time
from functools import wraps
import base64
import streamlit as st

def validate_and_convert_image(file_bytes, max_size_mb=7):
    """
    Validates image and converts to JPEG if needed
    Returns: (is_valid, image_bytes, mime_type, error_msg)
    """
    try:
        # Check size
        size_mb = len(file_bytes) / (1024 * 1024)
        if size_mb > max_size_mb:
            return False, None, None, f"Image too large ({size_mb:.1f}MB). Max: {max_size_mb}MB"

        # Try to open
        img = Image.open(io.BytesIO(file_bytes))

        # Convert unsupported formats to JPEG
        if img.format not in ["PNG", "JPEG", "WEBP"]:
            output = io.BytesIO()
            img.convert("RGB").save(output, format="JPEG", quality=85)
            return True, output.getvalue(), "image/jpeg", None

        # return True, file_bytes, f"image/{img.format.lower()}", None
        # Ensure mimetype is correct
        fmt = img.format.lower()
        if fmt == 'jpg': fmt = 'jpeg'
        return True, file_bytes, f"image/{fmt}", None

    except Exception as e:
        return False, None, None, f"Invalid image: {str(e)}"

def encode_image(image_bytes):
    """Encodes image bytes to base64 string."""
    return base64.b64encode(image_bytes).decode('utf-8')

def decode_image(base64_string):
    """Decodes base64 string to image bytes."""
    return base64.b64decode(base64_string)

def retry_with_backoff(max_retries=3, base_delay=1):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    # Check for rate limit errors (basic string check, adapt as needed for specific API errors)
                    if "rate_limit" in str(e).lower() or "429" in str(e):
                        delay = base_delay * (2 ** attempt)
                        st.warning(f"Rate limit hit. Retrying in {delay}s...")
                        time.sleep(delay)
                    else:
                        raise e
            raise Exception("Max retries exceeded")
        return wrapper
    return decorator

def check_token_limit(messages, max_tokens=1_000_000):
    """
    Rough estimate: 1 token approx 4 characters
    Truncate old messages if limit exceeded
    """
    total_chars = sum(len(str(m)) for m in messages)
    estimated_tokens = total_chars / 4

    if estimated_tokens > max_tokens * 0.9:  # 90% threshold
        st.warning("Context getting large. Clearing old messages...")
        # Keep system message if present, and last 10 messages
        if len(messages) > 0 and messages[0].get('role') == 'system':
             messages = [messages[0]] + messages[-10:]
        else:
             messages = messages[-10:]

    return messages
