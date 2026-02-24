# Model, Architecture, and Adding Custom Knowledge

This guide explains what AI model is being used, how the system works, and how to easily add your own knowledge base (like pages of documents) to the robot.

## 🤖 Model Being Used

### Primary Model: **GPT-Realtime**

- **Default Model**: `gpt-realtime` (OpenAI's real-time API model)
- **Configurable**: You can change it via the `MODEL_NAME` environment variable in `.env`
- **Voice Model**: Uses `gpt-4o-transcribe` for speech-to-text transcription
- **Vision Model**: 
  - Default: Uses `gpt-realtime` vision capabilities when camera tool is used
  - Optional: Can use local `SmolVLM2-2.2B-Instruct` model with `--local-vision` flag

### Model Configuration

The model is configured in `src/reachy_mini_conversation_app/config.py`:

```python
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-realtime")  # Default
```

To use a different model, add to your `.env`:
```env
MODEL_NAME=gpt-4o-realtime  # or another OpenAI realtime model
```

## 🔄 System Flow & Architecture

### High-Level Flow

```
┌─────────────────┐
│   User Voice    │
│   (Microphone)  │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  Reachy Mini Conversation App      │
│  ┌───────────────────────────────┐ │
│  │  OpenAI Realtime API          │ │
│  │  - Audio Input Processing     │ │
│  │  - GPT-Realtime Model         │ │
│  │  - Instructions/Prompt         │ │
│  │  - Tool Calling               │ │
│  └───────────────────────────────┘ │
└────────┬──────────────────────────┘
         │
         ├──► Robot Actions (dance, move_head, etc.)
         ├──► Audio Response (Text-to-Speech)
         └──► Vision Processing (if camera enabled)
```

### Detailed Flow

1. **Audio Input** → User speaks into microphone
2. **Transcription** → `gpt-4o-transcribe` converts speech to text
3. **Model Processing** → `gpt-realtime` processes the text with:
   - **System Instructions** (loaded from profile's `instructions.txt`)
   - **Available Tools** (dance, move_head, camera, etc.)
   - **Conversation Context**
4. **Response Generation** → Model generates:
   - Text response
   - Tool calls (if needed)
   - Audio output (via voice synthesis)
5. **Robot Actions** → Tools execute robot movements
6. **Audio Output** → Robot speaks the response

### Key Components

- **`OpenaiRealtimeHandler`**: Manages the OpenAI realtime API connection
- **`prompts.py`**: Loads and processes instructions from profiles
- **`tools/core_tools.py`**: Manages available robot tools
- **`profiles/`**: Contains personality/instruction configurations

## 📚 Adding Custom Knowledge (Easy Method)

You can easily add pages of knowledge by editing the profile's `instructions.txt` file. The system supports:

1. **Direct text in instructions.txt**
2. **Modular knowledge files** (using `[filename]` placeholders)
3. **Custom profiles** for different knowledge domains

### Method 1: Add Knowledge Directly to Instructions

**Step 1:** Choose or create a profile

```powershell
# Edit an existing profile
# Location: src/reachy_mini_conversation_app/profiles/<profile_name>/instructions.txt
```

**Step 2:** Add your knowledge at the top of `instructions.txt`:

```text
## KNOWLEDGE BASE

### Company Information
[Your page or two of knowledge here - paste it directly]

Example:
Our company, TechCorp, was founded in 2020. We specialize in AI robotics.
Our main products include:
- Reachy Mini robots
- Custom AI solutions
- Educational robotics kits

Our headquarters is located in Paris, France. We have 50 employees and
serve customers worldwide. Our mission is to make robotics accessible
to everyone.

### Product Details
[More knowledge here...]

[identities/witty_identity]  # Keep existing personality traits
[passion_for_lobster_jokes]  # Keep existing behaviors
```

**Step 3:** Set the profile in `.env`:

```env
REACHY_MINI_CUSTOM_PROFILE=your_profile_name
```

**Step 4:** Restart the conversation app

### Method 2: Create a Knowledge File (Modular Approach)

This is better for organizing large amounts of knowledge.

**Step 1:** Create a knowledge file in the prompts directory:

```powershell
# Create: src/reachy_mini_conversation_app/prompts/company_knowledge.txt
```

**Step 2:** Add your knowledge:

```text
## Company Knowledge Base

### About TechCorp
TechCorp was founded in 2020 and specializes in AI robotics.
We have 50 employees based in Paris, France.

### Products
- Reachy Mini robots: Educational and research robots
- Custom AI solutions: Tailored AI implementations
- Educational kits: Robotics learning materials

### Contact Information
Email: contact@techcorp.com
Phone: +33 1 23 45 67 89
Address: 123 Robotics Street, Paris, France
```

**Step 3:** Reference it in your profile's `instructions.txt`:

```text
[company_knowledge]  # This loads the knowledge file

[identities/witty_identity]
[passion_for_lobster_jokes]

## INSTRUCTIONS
When asked about the company, refer to the knowledge base above.
Be accurate and cite specific details when possible.
```

**Step 4:** The system automatically loads it when the profile is used!

### Method 3: Create a Custom Profile with Knowledge

**Step 1:** Create a new profile directory:

```powershell
mkdir src\reachy_mini_conversation_app\profiles\my_custom_profile
```

**Step 2:** Create `instructions.txt`:

```text
## KNOWLEDGE BASE
[Paste your pages of knowledge here]

## PERSONALITY
[identities/witty_identity]

## BEHAVIOR
When answering questions, use the knowledge base above.
Be concise but accurate. If you don't know something from the knowledge base,
say so clearly.
```

**Step 3:** Copy `tools.txt` from default profile:

```powershell
copy src\reachy_mini_conversation_app\profiles\default\tools.txt src\reachy_mini_conversation_app\profiles\my_custom_profile\tools.txt
```

**Step 4:** Set in `.env`:

```env
REACHY_MINI_CUSTOM_PROFILE=my_custom_profile
```

### Example: Adding a Product Manual

Let's say you want to add a 2-page product manual:

**File:** `src/reachy_mini_conversation_app/prompts/product_manual.txt`

```text
## Reachy Mini Product Manual

### Specifications
- Height: 40cm
- Weight: 2.5kg
- Degrees of Freedom: 6 (head movement)
- Connectivity: USB-C, WiFi
- Power: 12V DC adapter
- Operating System: Linux-based

### Features
1. Real-time audio conversation
2. Vision processing with camera
3. Programmable movements
4. Open source software
5. Modular design

### Setup Instructions
1. Connect power adapter
2. Connect USB-C cable to computer
3. Install Reachy Mini SDK
4. Start daemon: reachy-mini-daemon
5. Run applications

### Troubleshooting
- If robot doesn't respond: Check daemon is running
- If audio issues: Verify microphone permissions
- If connection fails: Restart daemon
```

**In your profile's `instructions.txt`:**

```text
[product_manual]

[identities/witty_identity]

When users ask about Reachy Mini specifications, features, setup, or troubleshooting,
refer to the product manual knowledge above. Be specific and accurate.
```

## 🎯 Best Practices for Adding Knowledge

### 1. **Structure Your Knowledge**
- Use clear headings (`##`, `###`)
- Organize by topics
- Use bullet points for lists

### 2. **Keep It Relevant**
- Focus on information the robot will need
- Remove unnecessary details
- Update regularly

### 3. **Test Your Knowledge**
- Ask questions about your knowledge base
- Verify the robot can find and cite information
- Refine if answers are inaccurate

### 4. **Use Modular Files**
- Create separate files for different topics:
  - `company_info.txt`
  - `product_specs.txt`
  - `faq.txt`
  - `policies.txt`

Then reference them:
```text
[company_info]
[product_specs]
[faq]
[policies]
```

### 5. **Context Instructions**
Add instructions on how to use the knowledge:

```text
## KNOWLEDGE USAGE RULES
- Always refer to the knowledge base when answering questions
- If information isn't in the knowledge base, say "I don't have that information"
- Cite specific details from the knowledge base
- Be accurate and don't make up information
```

## 📝 Quick Reference: File Locations

```
src/reachy_mini_conversation_app/
├── profiles/
│   ├── default/
│   │   ├── instructions.txt    ← Edit this or create new profile
│   │   └── tools.txt
│   ├── example/
│   │   ├── instructions.txt
│   │   └── tools.txt
│   └── your_profile/           ← Create your own
│       ├── instructions.txt    ← Add knowledge here
│       └── tools.txt
│
└── prompts/                     ← Shared knowledge files
    ├── default_prompt.txt
    ├── company_knowledge.txt    ← Create custom knowledge files here
    ├── product_manual.txt
    └── identities/
        └── witty_identity.txt
```

## 🔧 Configuration

### Set Profile via Environment Variable

In `.env`:
```env
REACHY_MINI_CUSTOM_PROFILE=your_profile_name
```

### Or Use Gradio UI

1. Open http://127.0.0.1:7860/
2. Go to "Personality" section
3. Select your profile
4. Click "Apply"

## 💡 Example Use Cases

### Use Case 1: Customer Support Robot
- Add FAQ knowledge base
- Add product information
- Add troubleshooting guides

### Use Case 2: Educational Assistant
- Add curriculum content
- Add lesson plans
- Add educational resources

### Use Case 3: Company Information Bot
- Add company history
- Add employee directory
- Add office locations and policies

## 🚀 Quick Start: Add Knowledge in 3 Steps

1. **Edit instructions.txt:**
   ```powershell
   notepad src\reachy_mini_conversation_app\profiles\default\instructions.txt
   ```

2. **Add your knowledge at the top:**
   ```text
   ## YOUR KNOWLEDGE
   [Paste your pages here]
   
   [existing content...]
   ```

3. **Restart the app:**
   ```powershell
   # Stop and restart Terminal 2
   reachy-mini-conversation-app --gradio
   ```

That's it! The robot now has access to your knowledge.

## 📊 How Knowledge is Loaded

1. App starts → Reads `REACHY_MINI_CUSTOM_PROFILE` from `.env`
2. Loads `profiles/<profile>/instructions.txt`
3. Expands `[filename]` placeholders → Loads files from `prompts/`
4. Sends complete instructions to GPT-Realtime model
5. Model uses this knowledge in every conversation

The knowledge is **always available** in the model's context, so it can reference it in any conversation!

---

**Note:** The model has a token limit, but for 1-2 pages of text, you should be well within limits. For very large knowledge bases (10+ pages), consider:
- Breaking into multiple modular files
- Using a vector database (advanced)
- Summarizing key points

