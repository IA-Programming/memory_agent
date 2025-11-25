import streamlit as st
import os
import json
import base64
import uuid
from openai import OpenAI
from dotenv import load_dotenv
import utils
import tools
from PIL import Image
import io

# Load environment variables
load_dotenv()

# Page Config
st.set_page_config(
    page_title="GraphRAG Memory Agent",
    page_icon="🧠",
    layout="wide"
)

# Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_images" not in st.session_state:
    st.session_state.uploaded_images = []

# API Setup
api_key = os.getenv("GOOGLE_API_KEY")
base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
agent_model = os.getenv("AGENT_MODEL", "gemini-2.5-flash")

if not api_key:
    st.error("⚠️ GOOGLE_API_KEY not found. Please set it in .env file.")
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

# Sidebar
with st.sidebar:
    st.title("🧠 GraphRAG Memory")

    st.subheader("📁 Upload Image")
    uploaded_files = st.file_uploader(
        "Upload images to discuss",
        type=["png", "jpg", "jpeg", "webp", "heic", "heif"],
        accept_multiple_files=True
    )

    if uploaded_files:
        # Process uploads immediately?
        # Or just store them in session state to be attached to the next message?
        # PRD: "Uploads image -> User asks question including image".
        # We'll store paths to temp files.

        # Clear previous if any? The logic says "Temporary, cleared on new session".
        # But `uploaded_files` persists in UI until cleared.
        pass

    st.subheader("🔧 Settings")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7)
    max_tokens = st.slider("Max Tokens", 100, 4096, 1000)

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.uploaded_images = []
        st.rerun()

# Main Chat Area
st.title("GraphRAG Memory Agent")

# Display Chat History
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
            # Display images if any attached to this message
            if "images" in msg:
                cols = st.columns(len(msg["images"]))
                for i, img_path in enumerate(msg["images"]):
                    st.image(img_path, width=150)
    elif msg["role"] == "assistant":
        with st.chat_message("assistant"):
            st.write(msg["content"])
            # If there are tool calls, we might want to show them?
            # The PRD says: "Tool calls: Expandable section showing input/output"
            if "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                     with st.expander(f"🔧 Tool Used: {tc['name']}"):
                         st.json({"input": tc['args'], "output": tc['result']})
            # Display retrieved images
            if "retrieved_images" in msg:
                 cols = st.columns(len(msg["retrieved_images"]))
                 for i, b64_img in enumerate(msg["retrieved_images"]):
                     try:
                         img_bytes = utils.decode_image(b64_img)
                         st.image(img_bytes, width=200, caption="Retrieved Memory")
                     except:
                         st.error("Failed to display retrieved image")


# Chat Input
prompt = st.chat_input("Type your message...")

if prompt:
    # 1. Handle new user message
    user_msg_obj = {"role": "user", "content": prompt}
    current_images = []

    # Process uploaded files if any
    if uploaded_files:
        # Check if these files were already processed in this session interaction
        # We use file names and sizes as a rough unique ID
        processed_files = st.session_state.get("processed_files", set())

        # Save to temp files
        # Check limit
        if len(uploaded_files) > 10:
            st.warning("Max 10 images allowed. Using first 10.")
            uploaded_files = uploaded_files[:10]

        for up_file in uploaded_files:
            file_id = f"{up_file.name}_{up_file.size}"
            if file_id in processed_files:
                continue

            # Validate
            is_valid, file_bytes, mime, err = utils.validate_and_convert_image(up_file.read())
            if not is_valid:
                st.error(f"Error with {up_file.name}: {err}")
                continue

            # Save temp
            temp_name = f"temp_{uuid.uuid4()}.jpg" # We force converted to jpg or kept original
            if "png" in mime: temp_name = temp_name.replace(".jpg", ".png")
            elif "webp" in mime: temp_name = temp_name.replace(".jpg", ".webp")

            with open(temp_name, "wb") as f:
                f.write(file_bytes)

            current_images.append(temp_name)
            processed_files.add(file_id)

        st.session_state.processed_files = processed_files
        user_msg_obj["images"] = current_images

    st.session_state.messages.append(user_msg_obj)

    # Rerun to show user message immediately? No, we continue execution.
    with st.chat_message("user"):
        st.write(prompt)
        if current_images:
            cols = st.columns(len(current_images))
            for i, img_path in enumerate(current_images):
                st.image(img_path, width=150)

    # 2. Prepare Agent Context
    # We need to construct messages for OpenAI API.
    # If images are present, we need to format them for Gemini (Vision).
    # OpenAI SDK for Gemini supports image input?
    # The PRD says "Send to Gemini 2.5 Flash (vision) for text description" for memory storage.
    # But for the CHAT, does it support images? Yes.
    # Format: {"role": "user", "content": [{"type": "text", "text": ...}, {"type": "image_url", "image_url": {"url": ...}}]}
    # Note: Gemini via OpenAI compat expects base64 data URI usually or specific format.
    # https://ai.google.dev/gemini-api/docs/openai#image-understanding
    # "To send images... use the standard OpenAI content part format..."

    api_messages = []

    # Iterate history
    # We might need to limit context
    history_to_send = utils.check_token_limit(st.session_state.messages)

    for m in history_to_send:
        role = m["role"]
        content = m["content"]

        if role == "user":
            msg_text = content
            if "images" in m and m["images"]:
                 # Append image paths to text for Agent visibility
                 paths_str = "\n".join([f"[Image File: {p}]" for p in m["images"]])
                 msg_text += f"\n\n{paths_str}"

            msg_content = [{"type": "text", "text": msg_text}]
            if "images" in m:
                for img_path in m["images"]:
                    with open(img_path, "rb") as f:
                        b64_data = base64.b64encode(f.read()).decode("utf-8")
                    # Guess mime
                    mime = "image/jpeg"
                    if img_path.endswith(".png"): mime = "image/png"
                    if img_path.endswith(".webp"): mime = "image/webp"

                    msg_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64_data}"}
                    })
            api_messages.append({"role": "user", "content": msg_content})
        elif role == "assistant":
            # If there were tool calls in history, we skip re-sending them strictly as tool_calls objects
            # unless we are maintaining full tool conversation history which is complex with Streamlit reruns.
            # Simplified: just send text content.
            # BUT for tool output to be useful, the model needs to see it.
            # We will attempt to reconstruct full conversation if possible, but Streamlit storage is simple here.
            # Let's just send the text response for previous turns.
            api_messages.append({"role": "assistant", "content": content})

    # System instruction?
    # Optional, but helpful.
    system_msg = {
        "role": "system",
        "content": "You are a helpful assistant with a long-term memory. Use 'memorize' to save important info and 'remember' to recall it. When memorizing images, the tool handles the description, you just pass the file path."
    }
    api_messages.insert(0, system_msg)

    # 3. Call Agent
    with st.chat_message("assistant"):
        # Placeholder for streaming or loading
        with st.spinner("Thinking..."):
            try:
                # Initial Call
                @utils.retry_with_backoff()
                def call_api(messages, tools_schema=None):
                    return client.chat.completions.create(
                        model=agent_model,
                        messages=messages,
                        tools=tools_schema,
                        temperature=temperature,
                        max_tokens=max_tokens
                    )

                response = call_api(api_messages, tools.tools_schema)

                msg = response.choices[0].message
                tool_calls = msg.tool_calls

                assistant_response_text = msg.content or ""

                # Handle Tool Calls
                if tool_calls:
                    # We have tool calls
                    # Add assistant message to history (it has null content usually if tool call)
                    # OpenAI requires the assistant message with tool_calls to be in history before tool response.

                    # We need to append this turn to api_messages
                    api_messages.append(msg)

                    executed_tools_info = []
                    retrieved_images_list = []

                    for tc in tool_calls:
                        func_name = tc.function.name
                        args = json.loads(tc.function.arguments)

                        # Special handling for memorize image:
                        # If user uploaded an image in THIS turn, and agent wants to memorize it.
                        # The agent might try to pass the image data or something.
                        # The tool expects "content" to be text or path.
                        # If content_type="image", content should be path.
                        # If the agent is smart, it sees the file path in the context? No, we didn't pass file path in text.
                        # We passed base64. The agent doesn't know the file path on disk.
                        # Workaround: The agent should call memorize with "image" type.
                        # But what does it put in "content"?
                        # We need to tell the agent the file path?
                        # Or we intercept.

                        # Strategy: When sending image to agent, we can include the file path in the text prompt?
                        # "User uploaded image: <path>".
                        # Let's modify the user message construction above.

                        tool_result = ""

                        if func_name in tools.tools_map:
                             # Pre-check for image memory
                             if func_name == "memorize" and args.get("content_type") == "image":
                                 # If content is empty or not a path, we might need to find the path from current user message.
                                 # If the user just uploaded it.
                                 if not args.get("content") or "temp" not in args.get("content"):
                                     if current_images:
                                         args["content"] = current_images[0] # Default to first image?
                                     else:
                                         tool_result = "Error: No image file found to memorize."

                             if not tool_result:
                                tool_result = tools.tools_map[func_name](**args)

                             executed_tools_info.append({
                                 "name": func_name,
                                 "args": args,
                                 "result": tool_result
                             })

                             # If remember returned images, extract them
                             if func_name == "remember":
                                 try:
                                     res_json = json.loads(tool_result)
                                     mems = res_json.get("memories", [])
                                     for m in mems:
                                         if m.get("type") == "image" and m.get("base64"):
                                             retrieved_images_list.append(m["base64"])
                                 except:
                                     pass

                             # Append tool output to api_messages
                             api_messages.append({
                                 "role": "tool",
                                 "tool_call_id": tc.id,
                                 "content": str(tool_result)
                             })

                    # Second Call to get final answer
                    final_res = call_api(api_messages)
                    assistant_response_text = final_res.choices[0].message.content

                    # Display Tool Usage
                    for et in executed_tools_info:
                        with st.expander(f"🔧 Tool Used: {et['name']}"):
                             st.json({"input": et['args'], "output": et['result']})

                # Display Final Response
                st.write(assistant_response_text)

                # Display Retrieved Images
                if 'retrieved_images_list' in locals() and retrieved_images_list:
                     cols = st.columns(len(retrieved_images_list))
                     for i, b64_img in enumerate(retrieved_images_list):
                         try:
                             img_bytes = utils.decode_image(b64_img)
                             st.image(img_bytes, width=200, caption="Retrieved Memory")
                         except:
                             pass

                # Save to Session State
                assistant_msg_obj = {
                    "role": "assistant",
                    "content": assistant_response_text
                }
                if 'executed_tools_info' in locals() and executed_tools_info:
                    assistant_msg_obj["tool_calls"] = executed_tools_info
                if 'retrieved_images_list' in locals() and retrieved_images_list:
                    assistant_msg_obj["retrieved_images"] = retrieved_images_list

                st.session_state.messages.append(assistant_msg_obj)

            except Exception as e:
                st.error(f"An error occurred: {e}")

    # Cleanup temp images?
    # We keep them for the session history.
    # They will be deleted when OS cleans temp or we can implement a cleanup.
    # For this prototype, we leave them.
