from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate

class MarketingAssistant:
    def __init__(self, model_name="llama3"):
        print(f"🤖 Ollama ({model_name}) yükleniyor...")
        self.llm = Ollama(model=model_name)
        
    def generate_retention_email(self, customer_info: dict, churn_reason: str):
        
        template = """
        You are a Customer Success Manager at a Telco company.
        A customer is at risk of Churn (leaving).
        
        Customer Profile:
        - Tenure: {tenure} months
        - Contract Type: {contract}
        - Monthly Spend: ${monthly_charges}
        
        Identified Risk Factor: {churn_reason}
        
        Task: Write a short, personalized retention email. Offer a specific discount based on their contract type.
        Sign off as 'Customer Success Team'.
        """
        
        prompt = PromptTemplate(
            input_variables=["tenure", "contract", "monthly_charges", "churn_reason"],
            template=template
        )
        
        chain = prompt | self.llm
        
        # Gerçek veri setindeki kolon isimlerini kullanıyoruz
        response = chain.invoke({
            "tenure": customer_info.get("tenure", "N/A"),
            "contract": customer_info.get("Contract", "N/A"),
            "monthly_charges": customer_info.get("MonthlyCharges", "N/A"),
            "churn_reason": churn_reason
        })
        
        return response

if __name__ == "__main__":
    assistant = MarketingAssistant()
    
    # Kaggle verisine uygun örnek
    sample_customer = {
        "tenure": 5,
        "Contract": "Month-to-month",
        "MonthlyCharges": 95.60
    }
    
    print("\n⏳ E-posta oluşturuluyor...")
    email = assistant.generate_retention_email(sample_customer, "Competitor offered better price")
    print("\n" + email)