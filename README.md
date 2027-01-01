# 🩺 First Aid Guide AI

### Multimodal & Multilingual AI-powered First Aid Assistance System using LLMs, Advanced RAG (Hybrid Search + BM25 + Cross-Encoder Reranking), Deep Learning-based Image Assessment, and Emergency Detection with Hindi & English support.

**First Aid Guide AI** is a multimodal and multilingual AI-powered first-aid assistance system designed to provide accessible preliminary first-aid guidance through text and image inputs.

The system combines Artificial Intelligence, Machine Learning, Deep Learning, Natural Language Processing, and Retrieval-Augmented Generation (RAG) to help users access first-aid information in **English and Hindi**.

## 🚀 Key Features

- **AI-Powered Chatbot:** Provides first-aid guidance through natural language conversations.
- **Image-Based Injury Assessment:** Uses a Deep Learning image classification model to analyze submitted injury images.
- **Multilingual Support:** Supports English and Hindi for accessible communication.
- **RAG-Based Knowledge Retrieval:** Retrieves relevant information from English and Hindi first-aid reference documents.
- **Emergency Detection:** Identifies potentially emergency-related messages using a Machine Learning model.
- **Nearby Hospital Finder:** Helps users locate nearby healthcare facilities.
- **First-Aid Knowledge Library:** Provides structured first-aid information in English and Hindi.
- **Emergency Contacts:** Provides access to important emergency contact information.



### 🔍 Advanced RAG Pipeline

Implemented an advanced Retrieval-Augmented Generation (RAG) pipeline to improve the relevance and quality of retrieved first-aid information.

**Key Components:**

- **Semantic Search:** Retrieves contextually relevant documents using vector embeddings.
- **BM25 Keyword Search:** Retrieves documents based on keyword relevance.
- **Hybrid Search:** Combines semantic and keyword-based retrieval to improve information retrieval.
- **Cross-Encoder Reranking:** Re-evaluates retrieved documents and ranks them based on query-context relevance.
- **Context-Aware Generation:** Provides the LLM with relevant retrieved context to generate grounded responses.
- **Multilingual Knowledge Retrieval:** Uses English and Hindi first-aid reference documents.

**RAG Workflow:**

User Query → Hybrid Search (Vector + BM25) → Result Fusion → Cross-Encoder Reranking → Context Selection → LLM Response




## 🧠 AI Technologies Used

| Area | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow / Keras |
| NLP | Natural Language Processing |
| Generative AI | Large Language Models |
| RAG | FAISS, Embeddings |
| Image Assessment | CNN-based image classification |
| Frontend | Streamlit |
| Database | PostgreSQL |
| Data Processing | Pandas, NumPy |

*Update this table if your final implementation uses different libraries.*

## 🏗️ System Architecture

```text
             User Input
                  |
          -----------------
          |               |
       Text Input      Image Input
          |               |
      AI Chatbot      Image Classifier
          |               |
      RAG Pipeline    Deep Learning Model
          |               |
      FAISS Search    Injury Classification
          |               |
          ------ Output ---
                  |
          First Aid Guidance
                  |
       ----------------------
       |                    |
 Emergency Detection   Hospital Finder
       |                    |
       ----------------------
                  |
           User Interface
```

## 🔬 How It Works

### 1. Text-Based Assistance
- User submits a first-aid-related question.
- The system processes the query.
- Relevant information is retrieved using the RAG pipeline.
- The AI generates a contextual response.

### 2. Image-Based Injury Assessment
- User uploads an injury image.
- The image is processed by the trained deep learning model.
- The model predicts the corresponding trained image class.
- The application presents the prediction with appropriate educational guidance.

### 3. Multilingual Assistance
- Users can interact in English or Hindi.
- First-aid reference documents are available in both languages.
- The system provides accessible first-aid information across language preferences.

### 4. Emergency Detection
- The system analyzes user messages.
- A trained machine learning model identifies potentially emergency-related queries.
- Emergency guidance and appropriate escalation information are presented.

### 5. Nearby Hospital Finder
- Helps users discover nearby healthcare facilities.
- Supports access to local medical assistance.

## 🛠️ Installation and Setup

### Prerequisites
- Python 3.10+
- Git
- VS Code
- Required API key(s), if applicable




### Step 1: Create Virtual Environment

```bash
python -m venv venv
```

### Step 2: Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the root directory.

```env
GROQ_API_KEY=your_api_key_here
```

Use the actual environment variables required by your application.

### Step 5: Run the Application

```bash
streamlit run app.py
```

`

## 📂 Project Modules

| Module | Purpose |

| app.py | Main Streamlit application |
| conversational_ai.py | AI conversational assistance |
| predict_image.py | Image prediction |
| emergency detection module | Emergency message classification |
| database.py | Database operations |
| models/ | Trained model files |
| vectorstore/ | FAISS vector database |
| data/ | First-aid reference documents |

## 🎯 Project Objectives

- Make first-aid information more accessible.
- Reduce language barriers in emergency information access.
- Explore multimodal AI for text and image-based interaction.
- Integrate RAG with generative AI for knowledge-grounded responses.
- Provide access to nearby healthcare facilities.

## 🔮 Future Enhancements

- Improve multilingual RAG retrieval.
- Enhance image classification performance.
- Add more Indian regional languages.
- Improve model evaluation and response reliability.
- Expand the first-aid knowledge base.

## ⚠️ Disclaimer

First Aid Guide AI is an educational assistance project and is not a substitute for professional medical advice, diagnosis, or treatment.

Image predictions are model-generated estimates and must not be treated as confirmed medical assessments.

For medical emergencies in India, contact **112** or seek immediate professional medical assistance. Do not delay emergency care while using this application.

## 👨‍💻 Developed By

**[Your Name]**

AI Engineer | Data Science | Machine Learning | Deep Learning | NLP | Generative AI

