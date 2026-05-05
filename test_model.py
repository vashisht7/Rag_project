from langchain_community.llms import Ollama
# Or if using the newer package: from langchain_ollama import OllamaLLM

def test_connection():
    print("Connecting to local Ollama with gemma4:e4b...")
    try:
        # Initialize the LLM
        llm = Ollama(model="gemma4:e4b")
        
        # Test the connection
        prompt = "Hello! Please reply with a short sentence acknowledging you are online."
        print(f"Prompting: {prompt}")
        
        response = llm.invoke(prompt)
        print("\n--- Response ---")
        print(response)
        print("----------------")
    except Exception as e:
        print(f"Error connecting to the model: {e}")

if __name__ == "__main__":
    test_connection()
