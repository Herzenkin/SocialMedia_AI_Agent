import os
from typing import List, Dict, Optional, Tuple, Any

import torch
from PIL import Image
from byaldi import RAGMultiModalModel
from pdf2image import convert_from_path
from qwen_vl_utils import process_vision_info
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor

# --- RAG CONFIGURATION ---

DATA_FOLDER = "data/"
INDEX_NAME = "image_index"
RETRIEVAL_MODEL_NAME = "vidore/colqwen2-v1.0"
GEN_MODEL_NAME = "Qwen/Qwen2-VL-2B-Instruct"


def get_device() -> str:
    """
    Determines the best available device (CUDA, MPS, or CPU).

    Returns:
        str: 'cuda', 'mps', or 'cpu'.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_pdf_images(data_folder: str) -> Dict[int, List[Image]]:
    """
    Converts PDFs in the data folder to images and stores them in memory.
    Files are sorted to ensure doc_id consistency between runs.

    Args:
        data_folder (str): path to the directory containing PDF files.

    Returns:
        Dict[int, List[Image]]: a dictionary where keys are document IDs (0-indexed based on filename sort order)
                                and values are lists of PIL Image objects (one per page).
    """
    if not os.path.exists(data_folder):
        raise FileNotFoundError(f"Data folder '{data_folder}' not found.")

    pdf_files = sorted([f for f in os.listdir(data_folder) if f.endswith('.pdf')])

    if not pdf_files:
        print(f"Warning: No PDF files found in {data_folder}")
        return {}

    print(f"Processing {len(pdf_files)} PDF files...")
    pdf_images = {}

    for doc_id, pdf_file in enumerate(pdf_files):
        pdf_path = os.path.join(data_folder, pdf_file)

        try:
            # Convert PDF pages to PIL Image objects
            images = convert_from_path(pdf_path)

            # Resize images to standard resolution for the model (448x448)
            resized_images = [img.resize((448, 448)) for img in images]

            pdf_images[doc_id] = resized_images
            print(f"  - Processed {pdf_file} (ID: {doc_id}, Pages: {len(resized_images)})")
        except Exception as e:
            print(f"  - Error processing {pdf_file}: {e}")

    return pdf_images


def load_retrieval_model(model_name: str, index_name: str, data_folder: str, device: str) -> RAGMultiModalModel:
    """
    Loads the ColQwen retrieval model via Bialdi wrapper.

    It checks if a pre-built index exists on disk:
    - if found - loads the existing index to save time.
    - if not found - creates a new index from the documents in `data_folder` and saves it.

    Args:
        model_name (str): the retrieval model name.
        index_name (str): the name of the local directory where the index is stored.
        data_folder (str): path to the source documents for indexing.
        device (str): the compute device to run the model on.

    Returns:
        RAGMultiModalModel: the initialized retrieval model ready for searching.
    """
    index_exists = False
    possible_index_paths = [
        os.path.join(".byaldi", index_name),
        index_name
    ]

    for path in possible_index_paths:
        if os.path.exists(path):
            index_exists = True
            break

    if index_exists:
        print(f"Loading existing index '{index_name}'...")
        try:
            model = RAGMultiModalModel.from_index(
                index_path=index_name,
                device=device
            )

            print("Index loaded successfully.")
            return model
        except Exception as e:
            print(f"Failed to load existing index: {e}. Proceeding to re-index.")

    print("Creating new index...")
    model = RAGMultiModalModel.from_pretrained(
        model_name,
        device=device
    )

    model.index(
        input_path=data_folder,
        index_name=index_name,
        store_collection_with_index=False,
        overwrite=True
    )

    print("Indexing complete.")
    return model


def load_VL_model(model_name: str, device: str) -> Tuple[Any, Any]:
    """
    Loads the Vision-Language generation model (Qwen2-VL) and its processor.

    Args:
        model_name (str): the generation model name.
        device (str): the compute device to load the model on.

    Returns:
        Tuple[Any, Any]: a tuple containing:
            - model: Qwen2VLForConditionalGeneration model object.
            - processor: Qwen2VLProcessor for encoding inputs and decoding outputs.
    """
    print(f"Loading generation model: {model_name}...")

    # Determine Torch Dtype based on device
    if device == "cuda":
        dtype = torch.bfloat16
    elif device == "mps":
        # Use float16 for Apple Silicon to save memory (bfloat16 supported on M2/M3 only)
        dtype = torch.float16
    else:
        dtype = torch.float32

    print(f"Using torch dtype: {dtype}")

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        # Option "auto" is unstable on Apple Silicon,
        # so in this case we use None and move it manual on device below
        device_map="auto" if device == "cuda" else None,
        torch_dtype=dtype
    )

    if device != "cuda":
        print(f"Moving model to {device}...")
        model.to(device)

    model.eval()

    min_pixels = 224 * 224
    max_pixels = 448 * 448
    processor = Qwen2VLProcessor.from_pretrained(
        model_name,
        min_pixels=min_pixels,
        max_pixels=max_pixels
    )

    return model, processor


def get_images_from_results(results: List[Dict[str, Any]], pdf_images: Dict[int, List[Image]]) -> List[Image]:
    """
    Retrieves the actual images corresponding to search results.
    The retrieval model returns metadata (doc_id, page_num). This function maps that
    metadata back to the actual image objects loaded in memory.

    Args:
        results (List[Dict[str, Any]]): a list of search results.
        pdf_images (Dict[int, List[Image]]): the in-memory dictionary of document images.

    Returns:
        List[Image]: a list of Image objects matching the search results.
    """
    if results is None:
        return []

    grouped_images = []
    for result in results:
        doc_id = result['doc_id']
        page_num = result['page_num']

        if doc_id in pdf_images:
            # Byaldi uses 1-based indexing for pages, while Python uses 0-based
            page_idx = page_num - 1
            if 0 <= page_idx < len(pdf_images[doc_id]):
                grouped_images.append(pdf_images[doc_id][page_idx])
            else:
                print(f"Warning: Page {page_num} out of range for doc {doc_id}")
        else:
            print(f"Warning: Doc ID {doc_id} not found in loaded images")

    return grouped_images


def query_with_rag(
        text_query: str,
        retrieval_model: RAGMultiModalModel,
        vl_model: Any,
        vl_processor: Any,
        pdf_images: Dict[int, List[Image]],
        device: str,
        retrieval_top_k: int = 3,
        max_new_tokens: int = 500
) -> str:
    """
    Executes the full RAG pipeline for a specific query.

    Steps:
    1. Uses `retrieval_model` to find the top-k relevant document pages (images).
    2. Constructs a chat template containing the retrieved images and the text query.
    3. Feeds this template into the VL model.
    4. Decodes and generates the text response.

    Args:
        text_query (str): the agent's query to search for.
        retrieval_model (RAGMultiModalModel): the initialized Byaldi model.
        vl_model (Any): the initialized Qwen2-VL model.
        vl_processor (Any): the Qwen2-VL processor.
        pdf_images (Dict[int, List[Image]]): the in-memory dictionary of document images.
        device (str): the compute device to run the model on.
        retrieval_top_k (int): number of relevant pages to retrieve. Defaults to 3.
        max_new_tokens (int): maximum length of the generated response. Defaults to 500.

    Returns:
        str: The generated text answer from the RAG.
    """
    if not text_query or text_query == "None":
        print("Error: Received empty or None query.")
        return "Error: No query provided for search. Please retry with a valid query."

    print(f"Querying: '{text_query}'")

    # Retrieve relevant images
    try:
        results = retrieval_model.search(text_query, k=retrieval_top_k)
    except Exception as e:
        print(f"Retrieval search failed: {e}")
        return f"Error during retrieval: {e}"

    retrieved_images = get_images_from_results(results, pdf_images)

    if not retrieved_images:
        return "No relevant information found in the documents."

    # Construct the chat template and prepare inputs for the VLM
    content_payload = [
        {"type": "image", "image": image} for image in retrieved_images
    ]
    content_payload.append({"type": "text", "text": text_query})

    chat_template = [{
        "role": "user",
        "content": content_payload
    }]

    text_prompt = vl_processor.apply_chat_template(
        chat_template,
        tokenize=False,
        add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(chat_template)

    inputs = vl_processor(
        text=[text_prompt],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(device)

    # Generate response
    with torch.no_grad():
        generated_ids = vl_model.generate(**inputs, max_new_tokens=max_new_tokens)

    # Decode response
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = vl_processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return output_text[0]


# --- AGENT INTERFACE FUNCTIONS ---

def initialize_rag():
    """
    Initializes the complete RAG system components.
    This is the main entry point used by external scripts (like agent.py) to load
    all necessary models and data into memory.

    Returns:
        Tuple:
            - retrieval_components: tuple containing (retrieval_model, pdf_images).
            - generation_components: tuple containing (vl_model, vl_processor, device).
    """
    if not os.path.exists(DATA_FOLDER):
        os.makedirs(DATA_FOLDER, exist_ok=True)

    device = get_device()
    print(f"Initializing RAG on device: {device}")

    # Load images
    pdf_images = load_pdf_images(DATA_FOLDER)

    # Load retrieval model
    retrieval_model = load_retrieval_model(
        model_name=RETRIEVAL_MODEL_NAME,
        index_name=INDEX_NAME,
        data_folder=DATA_FOLDER,
        device=device
    )

    # Load VL generation model
    vl_model, vl_processor = load_VL_model(
        model_name=GEN_MODEL_NAME,
        device=device
    )

    retrieval_components = (retrieval_model, pdf_images)
    generation_components = (vl_model, vl_processor, device)

    return retrieval_components, generation_components


def rag_search(query: Optional[str], retrieval_components, generation_components) -> str:
    """
    A wrapper function for the agent to perform a RAG search.

    Args:
        query (str): the query to search for.
        retrieval_components: tuple containing (retrieval_model, pdf_images).
        generation_components: tuple containing (vl_model, vl_processor, device).

    Returns:
        str: The text response derived from the retrieved document images.
    """
    if not query:
        return "Error: You must provide a 'query' argument to search the database."

    retrieval_model, pdf_images = retrieval_components
    vl_model, vl_processor, device = generation_components

    return query_with_rag(
        text_query=query,
        retrieval_model=retrieval_model,
        vl_model=vl_model,
        vl_processor=vl_processor,
        pdf_images=pdf_images,
        device=device
    )
