# pyrefly: ignore [missing-import]
import gradio as gr

# Import modular functions
from src.youtube import get_video_id, get_transcript, process, chunk_transcript
from src.llm import setup_credentials, define_parameters, initialize_gemini_llm
from src.vectorstore import setup_embedding_model, create_faiss_index, perform_similarity_search, retrieve
from src.rag import create_summary_prompt, create_summary_chain, create_qa_prompt_template, create_qa_chain, generate_answer

# Initialize variables to store the transcript after fetching and preprocessing
fetched_transcript = None
processed_transcript = ""

def summarize_video(video_url):
    global fetched_transcript, processed_transcript
    if video_url:
        fetched_transcript = get_transcript(video_url)
        processed_transcript = process(fetched_transcript)
    else:
        return "Please provide a valid YouTube URL."
    if processed_transcript:
        model_id, api_key = setup_credentials()
        llm = initialize_gemini_llm(
            model_id,
            api_key,
            define_parameters()
        )
        summary_prompt = create_summary_prompt()
        summary_chain = create_summary_chain(
            llm,
            summary_prompt
        )
        response = summary_chain.invoke(
            {"transcript": processed_transcript}
        )
        summary = (
            response.content
            if hasattr(response, "content")
            else response
        )
        return summary
    else:
        return "No transcript available. Please fetch the transcript first."

def answer_question(video_url, user_question):
    global fetched_transcript, processed_transcript
    if not processed_transcript:
        if video_url:
            fetched_transcript = get_transcript(video_url)
            processed_transcript = process(fetched_transcript)
        else:
            return "Please provide a valid YouTube URL."

    if processed_transcript and user_question:
        chunks = chunk_transcript(processed_transcript)
        model_id, api_key = setup_credentials()
        llm = initialize_gemini_llm(model_id, api_key, define_parameters())
        embedding_model = setup_embedding_model()
        faiss_index = create_faiss_index(chunks, embedding_model)
        qa_prompt = create_qa_prompt_template()
        qa_chain = create_qa_chain(llm, qa_prompt)
        answer = generate_answer(user_question, faiss_index, qa_chain)
        answer_text = (
            answer.content
            if hasattr(answer, "content")
            else answer
        )
        return answer_text
    else:
        return "Please provide a valid question and ensure the transcript has been fetched."

with gr.Blocks() as interface:
    video_url = gr.Textbox(label="YouTube Video URL", placeholder="Enter the YouTube Video URL")
    summary_output = gr.Textbox(label="Video Summary", lines=5)
    question_input = gr.Textbox(label="Ask a Question About the Video", placeholder="Ask your question")
    answer_output = gr.Textbox(label="Answer to Your Question", lines=5)
    summarize_btn = gr.Button("Summarize Video")
    question_btn = gr.Button("Ask a Question")
    transcript_status = gr.Textbox(label="Transcript Status", interactive=False)
    summarize_btn.click(summarize_video, inputs=video_url, outputs=summary_output)
    question_btn.click(answer_question, inputs=[video_url, question_input], outputs=answer_output)

if __name__ == "__main__":
    interface.launch(server_name="127.0.0.1", server_port=7860)
