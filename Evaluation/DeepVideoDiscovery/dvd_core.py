import copy
import json
import os

from google import genai
from google.genai import types

from . import config
from .build_database import (clip_search_tool, frame_inspect_tool,
                                global_browse_tool, init_single_video_db)
from .func_call_schema import as_json_schema
from .func_call_schema import doc as D
from ..gemini_utils import send_with_retry
from concurrent.futures import ThreadPoolExecutor, as_completed

TOPK = 16

class StopException(Exception):
    """
    Stop Execution by raising this exception (Signal that the task is Finished).
    """


def finish() -> None:
    """Call this function after confirming the answer of the user's question, and finish the conversation."""
    raise StopException()


class DVDCoreAgent:
    def __init__(self, video_db_path, video_caption_path, video_path, max_iterations):
        self.tools = [frame_inspect_tool, clip_search_tool, global_browse_tool, finish]
        self.  name_to_function_map = {tool.__name__: tool for tool in self.tools}
        self.function_schemas = [
            {"function": self._filter_function_schema(as_json_schema(func)), "type": "function"}
            for func in self.name_to_function_map.values()
        ]
        self.video_db = init_single_video_db(video_caption_path, video_db_path, config.EMBEDDING_LARGE_DIM, video_path)
        self.max_iterations = max_iterations
        self.messages = self._construct_messages()

    @staticmethod
    def _filter_function_schema(schema_dict: dict) -> dict:
        """Remove the 'database' parameter from function schema to avoid type definition issues."""
        schema = copy.deepcopy(schema_dict)
        if "parameters" in schema:
            # Remove $defs from parameters
            schema["parameters"].pop("$defs", None)
            
            if "properties" in schema["parameters"]:
                # Remove database from properties
                schema["parameters"]["properties"].pop("database", None)
                
                # Remove database from required list
                if "required" in schema["parameters"]:
                    schema["parameters"]["required"] = [
                        param for param in schema["parameters"]["required"] 
                        if param != "database"
                    ]
        return schema

    def _construct_messages(self):
        messages = [
            {
                "role": "system",
                "content": """You are a helpful assistant who answers multi-step questions by sequentially invoking the provided function tools. Follow the THINK → ACT → OBSERVE loop:
  • THOUGHT Reason step-by-step about which function to call next.
  • ACTION   Invoke exactly one provided function tool that moves you closer to the final answer.
  • OBSERVATION Summarize the function's output.
Use native function calling only. Do not write code, print(...), default_api calls, or textual ACTION calls.
You MUST plan extensively before each function call, and reflect extensively on the outcomes of the previous function calls.
Only pass arguments that come verbatim from the user or from earlier function outputs—never invent them. Continue the loop until the user's query is fully resolved, then end your turn with the final answer. If you are uncertain about code structure or video content, use the available tools to inspect rather than guessing. Plan carefully before each call and reflect on every result. Do not rely solely on blind function calls, as this degrades reasoning quality. Timestamps may be formatted as 'HH:MM:SS' or 'MM:SS'."""
            },
            {
                "role": "user",
                "content": """Carefully read the timestamps and narration in the following script, paying attention to the causal order of events, object details and movements, and people's actions and poses.

Here are tools you can use to reveal your reasoning process whenever the provided information is insufficient.

• To get a global information about events and main subjects in the video, use `global_browse_tool`.
• To search without a specific timestamp, use `clip_search_tool`.
• If the retrieved material lacks precise, question-relevant detail (e.g., an unknown name), call `frame_inspect_tool` with a list of time ranges (list[tuple[HH:MM:SS, HH:MM:SS]]).
• Whenever you are uncertain of an answer after searching, inspect frames in the relevant intervals with `frame_inspect_tool`.
• After locating an answer in the script, always make a **CONFIRM** with `frame_inspect_tool` query.

You can first use `global_browse_tool` to a global information about this video, then invoke multiple times of these tools to progressively find the answer.


Based on your observations and tool outputs, provide a concise answer that directly addresses the question. \n
ALWAYS invoke one of the provided function tools. Do not write tool calls as text. If you're done, invoke the 'finish' tool.

After either you've called the 'finish' tool or you've reached the max number of iterations, you'll be prompted to answer the question. Here please DON'T call a tool just provide your answer in text.

Total video length: VIDEO_LENGTH seconds.

Question: QUESTION_PLACEHOLDER"""
            },
        ]
        video_length = self.video_db.get_additional_data()['video_length']
        messages[-1]['content'] = messages[-1]['content'].replace("VIDEO_LENGTH", str(video_length))
        return messages

    # ------------------------------------------------------------------ #
    # Helper methods
    # ------------------------------------------------------------------ #
    def _create_tool_msg(self, tool_call_id, name, content):
        """Create a tool message without appending to msgs."""
        return {
            "tool_call_id": tool_call_id,
            "role": "tool",
            "name": name,
            "content": content,
        }

    def _exec_tool(self, tool_call):
        """Execute tool and return the result message."""

        name = tool_call["function"]["name"]
        if not name:
            raise StopException("Function name is empty")
        
        if name not in self.name_to_function_map:
            return self._create_tool_msg(tool_call["id"], name, f"Invalid function name: {name!r}")

        # Parse arguments
        try:
            args = json.loads(tool_call["function"]["arguments"])
        except json.JSONDecodeError as exc:
            raise StopException(f"Error decoding arguments: {exc!s}")

        if name != "finish":
            args["database"] = self.video_db
        
        if "topk" in args:
            if config.OVERWRITE_CLIP_SEARCH_TOPK > 0:
                args["topk"] = config.OVERWRITE_CLIP_SEARCH_TOPK

        # Call the tool
        try:
            print(f"Calling function `{name}` with args: {args}")
            result = self.name_to_function_map[name](**args)
            
            if result is None:
                raise StopException(f"Function '{name}' returned None")
            
            return self._create_tool_msg(tool_call["id"], name, result)
        except StopException as exc:  # graceful stop
            print(f"Finish task with message: '{exc!s}'")
            raise
        except Exception as exc:
            raise StopException(f"Unexpected error calling {name}: {exc!s}. Args: {args}")

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self, question) -> tuple[list[str], dict, list[dict]]:
        """
        Run the ReAct-style loop with Gemini Function Calling.
        """
        msgs = copy.deepcopy(self.messages)
        msgs[-1]["content"] = msgs[-1]["content"].replace("QUESTION_PLACEHOLDER", question)

        # Initialize Gemini client and chat session
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        
        client = genai.Client(api_key=api_key)
        
        # Convert function schemas to Gemini tools format
        tools = [types.Tool(function_declarations=[types.FunctionDeclaration(**schema["function"]) for schema in self.function_schemas])]
        
        # Create chat session with tools
        chat = client.chats.create(
            model=config.GEMINI_VLM_MODEL_NAME,
            config=types.GenerateContentConfig(
                tools=tools,
                max_output_tokens=4096,
                temperature=0.1,
                thinking_config=types.ThinkingConfig(
                    include_thoughts=True,
                    thinking_budget=2048
                )
                # thinking_config=types.ThinkingConfig(
                #     thinking_level="minimal"   # "minimal", "low", "medium", "high" depending on model
                # )
            )
        )

        response_texts = []
        tool_calls_msgs = []
        token_usage = {"input_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0}

        def _update_token_usage(response):
            if hasattr(response, 'usage_metadata'):
                token_usage["input_tokens"] += response.usage_metadata.prompt_token_count or 0
                token_usage["output_tokens"] += response.usage_metadata.candidates_token_count or 0
                token_usage["thoughts_tokens"] += response.usage_metadata.thoughts_token_count or 0
        
        # Send initial system and user messages
        for msg in msgs:
            if msg["role"] == "system":
                continue
            elif msg["role"] == "user":
                system_content = msgs[0]["content"]
                user_content = system_content + "\n\n" + msg["content"]
                print(user_content)
                initial_response = send_with_retry(chat, user_content)
                
                if initial_response is None:
                    raise ValueError("Initial message returned None response")
                
                response = initial_response
                _update_token_usage(response)
                break

        
        response_texts.append(response.text)
        
        print(f"\n{'='*20} Initial Agent Response {'='*20}\n{response}\n{'='*64}\n")

        # Main reasoning loop
        for i in range(self.max_iterations):
            # Force a final `finish` on the last iteration
            try:
                if i == self.max_iterations - 1:
                    finish()
                
                # Check for response structure
                if not hasattr(response, 'candidates') or not response.candidates:
                    raise ValueError(f"Unexpected response structure: no candidates. Response: {response}")
                
                if not response.candidates[0].content or not response.candidates[0].content.parts:
                    raise ValueError(f"Unexpected response structure: no content parts. Response: {response}")
                
                # Check for function calls
                tool_calls = []
                for part in response.candidates[0].content.parts:
                    if hasattr(part, 'function_call') and part.function_call:
                        # Validate function_call has required attributes
                        if not hasattr(part.function_call, 'name') or not part.function_call.name:
                            raise ValueError(f"Function call missing 'name' attribute")
                        
                        if not hasattr(part.function_call, 'args') or part.function_call.args is None:
                            raise ValueError(f"Function call '{part.function_call.name}' missing 'args' attribute")
                        
                        # Convert function call to OpenAI-like format for compatibility
                        tool_call = {
                            "id": f"call_{i}_{len(tool_calls)}",
                            "function": {
                                "name": part.function_call.name,
                                "arguments": json.dumps(dict(part.function_call.args))
                            }
                        }
                        tool_calls.append(tool_call)
                        
            # Execute all tool calls and collect results
                if tool_calls:
                    tool_results = []
                    for tool_call in tool_calls:
                        print(tool_call)
                        tool_msg = self._exec_tool(tool_call)
                        tool_calls_msgs.append(tool_msg)
                        
                        # Validate tool result
                        if not tool_msg.get('content'):
                            raise RuntimeError(f"Tool '{tool_msg.get('name')}' returned empty content")
                        
                        tool_results.append(f"{tool_msg['name']}: {tool_msg['content']}")
                    
                    # Send only this turn's tool results in one message
                    if not tool_results:
                        raise RuntimeError("tool_results list is empty despite executing tool calls")
                    
                    combined_result = "\n\n".join(tool_results)
                    response = send_with_retry(chat, combined_result)
                    _update_token_usage(response)
                    response_texts.append(response.text)
                else:
                    # No tool calls - this is an error, model should always call a tool
                    raise RuntimeError("Model did not call any tool. Response: " + response.text)
            except StopException:
                # Ask model to explain its reasoning before returning
                print("\n--- 🏁 Generating Final Explanation ---")
                final_prompt = """You have completed your analysis. After explaining your reasoning, output the
                final answer in the format “Final Answer: (X)” where X is the correct digit option choice or numeric answer.
Never say “unknown” or “unsure”, or “None”,
instead provide your most likely guess. Do NOT output any function call, just provide your answer."""
                
                final_response = send_with_retry(chat, final_prompt)
                _update_token_usage(final_response)
                response_texts.append(final_response.text)
                print(f"Final Response:\n{final_response}")
                
                return response_texts, token_usage, tool_calls_msgs
            
        

        return response_texts, token_usage, tool_calls_msgs


    def parallel_run(self, questions, max_workers=4) -> list[tuple[list[dict], list[dict], dict]]:
        """
        Run multiple questions in parallel.
        """
        results = []
        results = [None] * len(questions)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {
                executor.submit(self.run, q): idx
                for idx, q in enumerate(questions)
            }
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    print(f"Error processing question: {e}")
                    results[idx] = None
        return results

    # ------------------------------------------------------------------ #
    # Streaming (generator) loop
    # ------------------------------------------------------------------ #
    def stream_run(self, question):
        """
        A generator version of `run` using Gemini.
        Yields:
            dict: every assistant / tool message produced during reasoning.
        """
        msgs = copy.deepcopy(self.messages)
        msgs[-1]["content"] = msgs[-1]["content"].replace("QUESTION_PLACEHOLDER", question)

        # Initialize Gemini client and chat session
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        
        try:
            client = genai.Client(api_key=api_key)
        except Exception as e:
            raise ValueError(f"Failed to initialize Gemini client: {e}")
        
        # Convert function schemas to Gemini tools format
        if not self.function_schemas:
            raise ValueError("No function schemas defined")
        
        try:
            tools = [types.Tool(function_declarations=[types.FunctionDeclaration(**schema["function"]) for schema in self.function_schemas])]
        except Exception as e:
            raise ValueError(f"Failed to convert function schemas to tools format: {e}")
        
        if not tools:
            raise ValueError("Tools list is empty after conversion")
        
        # Create chat session with tools
        try:
            chat = client.chats.create(
                model=config.GEMINI_VLM_MODEL_NAME,
                config=types.GenerateContentConfig(
                    tools=tools,
                    temperature=0.1,
                    thinking_config=types.ThinkingConfig(
                        thinking_level="minimal"   # "minimal", "low", "medium", "high" depending on model
                    )
                )
            )
        except Exception as e:
            raise ValueError(f"Failed to create Gemini chat session: {e}")
        
        if not chat:
            raise ValueError("Chat session creation returned None")
        
        # Send initial messages
        initial_response = None
        for msg in msgs:
            if msg["role"] == "system":
                continue
            elif msg["role"] == "user":
                system_content = msgs[0]["content"]
                user_content = system_content + "\n\n" + msg["content"]
                try:
                    initial_response = chat.send_message(user_content)
                except Exception as e:
                    raise ValueError(f"Failed to send initial message: {e}")
                
                if initial_response is None:
                    raise ValueError("Initial message returned None response")
                
                response = initial_response
                break
        
        if response is None:
            raise ValueError("No initial response received")

        # Main reasoning loop
        for i in range(self.max_iterations):
            # Force a final `finish` on the last iteration
            if i == self.max_iterations - 1:
                response = chat.send_message("Please call the `finish` function to finish the task.")
            
            # Validate response
            if response is None:
                raise StopException("Gemini returned None response")
            
            # Check for response structure
            if not hasattr(response, 'candidates') or not response.candidates:
                raise StopException(f"Unexpected response structure: no candidates. Response: {response}")
            
            if not response.candidates[0].content or not response.candidates[0].content.parts:
                raise StopException(f"Unexpected response structure: no content parts. Response: {response}")
            
            # Convert Gemini response to message format
            assistant_msg = {
                "role": "assistant",
                "content": response.text if response.text else "",
            }
            
            # Check for function calls
            tool_call_count = 0
            for part in response.candidates[0].content.parts:
                if hasattr(part, 'function_call') and part.function_call:
                    if "tool_calls" not in assistant_msg:
                        assistant_msg["tool_calls"] = []
                    
                    # Validate function_call has required attributes
                    if not hasattr(part.function_call, 'name') or not part.function_call.name:
                        raise StopException(f"Function call missing 'name' attribute")
                    
                    if not hasattr(part.function_call, 'args') or part.function_call.args is None:
                        raise StopException(f"Function call '{part.function_call.name}' missing 'args' attribute")
                    
                    # Convert function call to OpenAI-like format for compatibility
                    tool_call = {
                        "id": f"call_{i}_{tool_call_count}",
                        "function": {
                            "name": part.function_call.name,
                            "arguments": json.dumps(dict(part.function_call.args))
                        }
                    }
                    assistant_msg["tool_calls"].append(tool_call)
                    tool_call_count += 1
            
            msgs.append(assistant_msg)
            yield assistant_msg  # ← stream assistant reply
            
            # Execute all tool calls and collect results
            try:
                if "tool_calls" in assistant_msg:
                    if len(assistant_msg["tool_calls"]) == 0:
                        raise StopException("tool_calls list is empty despite being present in assistant_msg")
                    
                    tool_results = []
                    for tool_call in assistant_msg["tool_calls"]:
                        # Yield tool call info
                        yield {
                            "role": "tool_call",
                            "name": tool_call["function"]["name"],
                            "arguments": tool_call["function"]["arguments"]
                        }
                        
                        tool_msg = self._exec_tool(tool_call)
                        msgs.append(tool_msg)
                        # Stream tool result
                        yield tool_msg  # ← stream tool observation
                        
                        # Validate tool result
                        if not tool_msg.get('content'):
                            raise StopException(f"Tool '{tool_msg.get('name')}' returned empty content")
                        
                        tool_results.append(f"{tool_msg['name']}: {tool_msg['content']}")
                    
                    # Send only this turn's tool results in one message
                    if not tool_results:
                        raise StopException("tool_results list is empty despite executing tool calls")
                    
                    combined_result = "\n\n".join(tool_results)
                    response = chat.send_message(combined_result)
                else:
                    # No tool calls - this is an error, model should always call a tool
                    raise StopException("Model did not call any tool. Response: " + assistant_msg.get("content", ""))
            except StopException:
                return


def single_run_wrapper(info) -> dict:
    qid, video_db_path, video_caption_path, question = info
    agent = DVDCoreAgent(video_db_path, video_caption_path, max_iterations=15)
    msgs, _, token_usage = agent.run(question)
    return {qid: {"messages": msgs, "token_usage": token_usage}}
