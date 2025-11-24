import json
import time

import requests

import rag

# --- AGENT CONFIGURATION ---

# IMPORTANT: SET YOUR GEMINI API KEY HERE
GEMINI_API_KEY = ""

GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent?key={GEMINI_API_KEY}"


def call_gemini_with_prompt(system_prompt: str, user_prompt: str, history: list = None) -> str:
    """
    Calls the Gemini API via REST to generate content.
    Includes logic for handling conversation history and simple exponential backoff
    for transient API errors.

    Args:
        system_prompt (str): system instruction that defines the agent's persona and rules.
        user_prompt (str): specific input or query from the user (or tool output).
        history (list, optional): a list of previous message dictionaries to maintain context. Defaults to None.

    Returns:
        str: The generated text response from the Gemini.
             Returns a JSON error string if the API key is missing or calls fail.
    """
    if not GEMINI_API_KEY:
        return json.dumps({"error": "GEMINI_API_KEY is not set."})

    headers = {'Content-Type': 'application/json'}

    messages = []

    if history:
        messages.extend(history)

    messages.append({
        "role": "user",
        "parts": [{"text": user_prompt}]
    })

    payload = {
        "contents": messages,
        "systemInstruction": {
            "parts": [{"text": system_prompt}]
        },
        "generationConfig": {
            "temperature": 0.5,
            "topP": 0.95,
            "topK": 40,
            "responseMimeType": "application/json"
        }
    }

    delay = 1.0
    for attempt in range(3):
        try:
            response = requests.post(GEMINI_API_URL, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            return result['candidates'][0]['content']['parts'][0]['text']

        except Exception as e:
            print(f" - API Error: {e}. Retrying...")
            time.sleep(delay)
            delay *= 2

    return json.dumps({"error": "GEMINI API call failed."})


def generate_linkedin_post_tool(context: str, query: str, critique_notes: str = None) -> str:
    """
    Agent Tool to generate a LinkedIn post draft.
    It constructs a prompt for the LLM that incorporates the RAG context, the query,
    and any critique notes from previous iterations.

    Args:
        context (str): context information retrieved from the RAG system.
        query (str): the subject of the LinkedIn post.
        critique_notes (str, optional): "feedback" from the Critique Agent Tool to improve the draft.

    Returns:
        str: JSON string containing the 'post_draft'.
    """
    print(f"\n  - [Tool Call: generate_linkedin_post] Query: {query}")

    # Defining "Social Media Manager" persona
    system_prompt = """
    You are a social media manager for Ciklum AI Academy.
    Write a professional LinkedIn post (5-7 sentences).

    Guidelines:
    - Strong hook.
    - Explain the core concept from context.
    - Mention "@Ciklum GenAI Academy".
    - No emojis/hashtags.

    MANDATORY FOOTER:
    - At the very end of the post, add a new paragraph stating: 
      "* This post is completely generated with an AI Agent using Multimodal RAG system (ColQwen2 + Qwen2-VL) and Gemini 2.5 Flash.
      This agent is capable of performing autonomous reasoning, taking meaningful tool-based actions, and reflecting on its own decisions and performance."

    Respond ONLY with JSON: {"post_draft": "text..."}
    """

    # Defining query with post subject
    user_prompt = f"Subject: {query}\n\nContext:\n{context}\n\n"

    if critique_notes:
        user_prompt += f"--- \nCRITIQUE TO ADDRESS:\n{critique_notes}\n--- \n"

    return call_gemini_with_prompt(system_prompt, user_prompt)


def critique_post_tool(post_draft: str) -> str:
    """
    Agent Tool to critique a LinkedIn post draft.
    It acts as a 'Critic' agent, checking the draft against specific requirements
    (length, hook, mentions, footer).

    Args:
        post_draft (str): the text of the LinkedIn post to review.

    Returns:
        str: JSON string containing 'critique_notes' with new suggestions or 'APPROVED'.
    """
    print("\n  - [Tool Call: critique_post] Reviewing draft...")

    # Defining "Critique" persona
    system_prompt = """
    You are a Senior Marketing Manager. Critique this draft.
    Checklist: 
    1. 5-7 sentences? 
    2. Strong hook? 
    3. Mentions '@Ciklum GenAI Academy'? 
    4. No emojis? 
    5. Contains the specific AI Agent footer containing explanation about generated nature of this post?

    Respond ONLY with JSON: {"critique_notes": "notes..."} OR {"critique_notes": "APPROVED"}
    """

    # Defining draft
    user_prompt = f"Draft:\n{post_draft}"

    return call_gemini_with_prompt(system_prompt, user_prompt)


# --- THE AGENT ORCHESTRATOR ---

def run_agent_loop(user_query: str, retrieval_components, generation_components) -> None:
    """
    Executes the main ReAct loop for the agent.
    Process:
    1. Uses the `orchestrator_system_prompt` to define the agent's behavior and available tools.
    2. Iteratively:
       - Sends the conversation history to Gemini to get a thought and a tool call.
       - Parses the JSON response.
       - Executes the requested tool (RAG search, draft, or critique).
       - Updates the `working_memory` with the tool results.
       - Appends the tool output back to the conversation history.
    3. Loops until the agent calls the 'finish' tool or max turns is reached.

    Args:
        user_query (str): the high-level task description input by the user.
        retrieval_components: RAG retrieval model/index components.
        generation_components: RAG generation model components.
    """
    print(f"--- AGENT STARTED: \"{user_query}\" ---")

    orchestrator_system_prompt = """
    You are an autonomous AI agent.

    Process:
    1. Get Context -> call `rag_search(query="...")`
    2. Draft Post -> call `generate_linkedin_post(query="...")` (Context is auto-injected)
    3. Reflect -> call `critique_post(post_draft="...")`
    4. Finalize -> If critique is APPROVED, call `finish(final_post="...")`.

    AVAILABLE TOOLS (JSON Format):
    - rag_search: {"name": "rag_search", "args": {"query": "string"}}
    - generate_linkedin_post: {"name": "generate_linkedin_post", "args": {"query": "string"}}
    - critique_post: {"name": "critique_post", "args": {"post_draft": "string"}}
    - finish: {"name": "finish", "args": {"final_post": "The final approved text string with mandatory footer"}}

    Respond ONLY with JSON: {"thought": "Reasoning...", "tool_call": {"name": "...", "args": {...}}}
    """

    # Wraps the RAG search results into JSON string format expected by the Agent
    def rag_search_wrapper(query):
        print(f"\n  - [Tool Call: rag_search] Query: {query}")

        search_results = rag.rag_search(query, retrieval_components, generation_components)
        return json.dumps(search_results)

    # Agent Tool Execution Registry
    tool_registry = {
        "rag_search": rag_search_wrapper,
        "generate_linkedin_post": generate_linkedin_post_tool,
        "critique_post": critique_post_tool
    }

    conversation_history = []
    working_memory = {"task": user_query}
    current_prompt = user_query

    max_turns = 10
    turn = 0

    while turn < max_turns:
        turn += 1
        print(f"\n--- AGENT THINKING (Turn {turn}) ---")

        # Processing the current iteration of Agent command execution to Gemini
        agent_response_json = call_gemini_with_prompt(orchestrator_system_prompt, current_prompt, conversation_history)

        # Clean up response if it contains Markdown code blocks
        if agent_response_json.startswith("```json"):
            agent_response_json = agent_response_json.replace("```json", "").replace("```", "")
        elif agent_response_json.startswith("```"):
            agent_response_json = agent_response_json.replace("```", "")

        # Adding the current Gemini answer to history
        conversation_history.append({
            "role": "model",
            "parts": [{"text": agent_response_json}]
        })

        try:
            resp = json.loads(agent_response_json)
            tool_name = resp.get("tool_call", {}).get("name")
            tool_args = resp.get("tool_call", {}).get("args", {})
            print(f"THOUGHT: {resp.get('thought')}")
        except Exception as e:
            print(f"Error parsing JSON: {e}")
            print(f"Raw output: {agent_response_json}")
            break

        # Handling "Finish" command
        if tool_name == "finish":
            final_post = tool_args.get('final_post')
            if final_post:
                print(f"\n=== FINAL POST ===\n{final_post}\n==================")
            else:
                # Fallback if the model forgets the arg, then grab previous version from the working memory
                print(
                    f"\n=== FINAL POST (Recovered from Memory) ===\n{working_memory.get('post_draft')}\n==================")
            break

        if tool_name in tool_registry:
            args = {}

            if tool_name == "rag_search":
                args["query"] = tool_args.get("query")
            elif tool_name == "generate_linkedin_post":
                # Augmenting context from working memory
                args = {
                    "context": working_memory.get("rag_context", "No context found yet."),
                    "query": tool_args.get("query", working_memory.get("query")),
                    "critique_notes": working_memory.get("critique_notes")
                }
            elif tool_name == "critique_post":
                # If Gemini doesn't provide the draft in args, we retrieve it from working memory.
                draft_arg = tool_args.get("post_draft")
                if draft_arg:
                    args = {"post_draft": draft_arg}
                else:
                    args = {"post_draft": working_memory.get("post_draft")}

            try:
                # Executing the selected Agent Tool
                result_json = tool_registry[tool_name](**args)
                print(f"\n  - Result: {str(result_json)[:500]}...")

                # Updating working memory with Agent Tool results
                try:
                    result_dict = json.loads(result_json)
                    if isinstance(result_dict, dict):
                        if tool_name == "rag_search":
                            working_memory["rag_context"] = result_json
                            working_memory["query"] = tool_args.get("query")
                        elif tool_name == "generate_linkedin_post":
                            working_memory["post_draft"] = result_dict.get("post_draft")
                            # Clear old critique notes after a new draft
                            working_memory["critique_notes"] = None
                        elif tool_name == "critique_post":
                            working_memory["critique_notes"] = result_dict.get("critique_notes")
                except:
                    # If Tool output isn't JSON, just store it as raw if needed (mostly for RAG)
                    if tool_name == "rag_search":
                        working_memory["rag_context"] = result_json

                # Building the prompt with results for the next iteration of Agent command execution
                current_prompt = f"Tool {tool_name} returned: {result_json}"

                # Adding the current prompt to history
                conversation_history.append({
                    "role": "user",
                    "parts": [{"text": current_prompt}]
                })

            except Exception as e:
                print(f"Tool Execution Error: {e}")
                break
        else:
            print(f"Unknown tool: {tool_name}")
            break
        time.sleep(1)


if __name__ == "__main__":
    if not GEMINI_API_KEY:
        print("ERROR: Set GEMINI_API_KEY in agent.py")
    else:
        print("Initializing AI Agent & RAG... (This may take some time)")
        col, model = rag.initialize_rag()

        if col:
            print("\nAgent Initialized and Ready.")
            while True:
                print("\n" + "=" * 50)
                try:
                    user_task = input("Enter your agent task or type 'exit' to quit: ").strip()
                except KeyboardInterrupt:
                    print("\nExiting...")
                    break

                if user_task.lower() in ["exit", "quit", "q"]:
                    print("Goodbye!")
                    break

                if not user_task:
                    continue

                run_agent_loop(user_task, col, model)
