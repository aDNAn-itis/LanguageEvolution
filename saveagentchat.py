#!/usr/bin/env python3
import os
import glob
import json

# Paths
BRAIN_DIR = os.path.expanduser("~/.gemini/antigravity-cli/brain")
OLD_CODE_FILE = os.path.expanduser("~/Desktop/Sakana_ai/LanguageEvolution/agent_responses_only.md")
NEW_IDEA_FILE = os.path.expanduser("~/Desktop/Sakana_ai/LanguageEvolution/Implementation_Brainstorming.md")
STATE_FILE = os.path.expanduser("~/Desktop/Sakana_ai/LanguageEvolution/chat_archive_state.json")

def get_latest_transcript():
    search_pattern = os.path.join(BRAIN_DIR, "*", ".system_generated", "logs", "transcript_full.jsonl")
    transcript_files = glob.glob(search_pattern)
    if not transcript_files:
        print("No transcripts found.")
        return None
    return max(transcript_files, key=os.path.getmtime)

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    return {
        "_description": "This file tracks the last processed message ID. It ensures no duplicates are written."
    }

def save_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=4)

def append_new_messages(transcript_path):
    state = load_state()
    last_processed_step = state.get(transcript_path, -1)
    max_step_in_current_run = last_processed_step
    
    # We will track two separate strings to write to two different files
    old_code_content = ""
    new_idea_content = ""
    
    new_messages_count = 0
    
    try:
        with open(transcript_path, 'r', encoding='utf-8') as f:
            # We need to look ahead to see what the AGENT's response tag is, to know where to route the USER's prompt.
            # So we will store the current user prompt temporarily.
            pending_user_prompt = ""
            
            for line in f:
                try:
                    data = json.loads(line)
                    step_index = data.get("step_index", -1)
                    
                    if step_index <= last_processed_step:
                        continue
                        
                    step_type = data.get("type")
                    content = data.get("content", "")
                    
                    if not content:
                        continue
                        
                    if step_type == "USER_INPUT":
                        content = content.replace("<USER_REQUEST>\n", "").replace("\n</USER_REQUEST>", "")
                        pending_user_prompt = f"## 👤 YOU:\n{content}\n\n---\n\n"
                        new_messages_count += 1
                        
                    elif step_type == "PLANNER_RESPONSE":
                        new_messages_count += 1
                        agent_reply = f"## 🤖 AGENT:\n{content}\n\n---\n\n"
                        
                        # THE ROUTING LOGIC (The Brains of the Script)
                        # If the agent uses the [DO_NOT_LOG] tag, we skip saving this conversation entirely.
                        if "[DO_NOT_LOG]" in content:
                            pending_user_prompt = "" # clear it without saving
                        elif "[NEW_IDEA]" in content:
                            new_idea_content += pending_user_prompt + agent_reply
                            pending_user_prompt = "" # clear it
                        elif "[OLD_CODE]" in content:
                            old_code_content += pending_user_prompt + agent_reply
                            pending_user_prompt = "" # clear it
                        # If no tag is found, we also skip saving to keep the logs clean.
                        else:
                            pending_user_prompt = "" # clear it
                            
                    if step_index > max_step_in_current_run:
                        max_step_in_current_run = step_index
                        
                except json.JSONDecodeError:
                    continue
                    
        # Write to OLD CODE file
        if old_code_content:
            with open(OLD_CODE_FILE, 'a', encoding='utf-8') as f1:
                if f1.tell() == 0: f1.write("# Agent & User Brainstorming Archive\n\n")
                f1.write(old_code_content)
                
        # Write to NEW IDEA file
        if new_idea_content:
            with open(NEW_IDEA_FILE, 'a', encoding='utf-8') as f2:
                if f2.tell() == 0: f2.write("# Implementation Brainstorming\n\n")
                f2.write(new_idea_content)
                
        if new_messages_count > 0:
            state[transcript_path] = max_step_in_current_run
            save_state(state)
            print(f"Appended {new_messages_count} new messages total (routed by tags).")
        else:
            print("No new messages to append.")
            
    except Exception as e:
        print(f"Error reading transcript: {e}")

if __name__ == "__main__":
    latest_transcript = get_latest_transcript()
    if latest_transcript:
        append_new_messages(latest_transcript)
