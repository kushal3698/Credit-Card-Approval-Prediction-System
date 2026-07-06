import os
import pickle
from dotenv import load_dotenv

load_dotenv()

def deploy_model_to_wml():
    apikey = os.getenv("WATSON_APIKEY")
    space_id = os.getenv("WATSON_SPACE_ID")
    wml_url = os.getenv("WATSON_URL", "https://us-south.ml.cloud.ibm.com")
    
    print("--- IBM Watson Machine Learning Deployment Pipeline ---")
    
    if not apikey or not space_id:
        print("Status: WML Credentials not found in .env. Running in SIMULATED Mode.")
        print("To run live, define WATSON_APIKEY and WATSON_SPACE_ID in your .env file.")
        print("\n[Simulation Steps]")
        print("1. Initializing Watson ML API client with URL:", wml_url)
        print("2. Setting default cloud space ID: simulated-space-id-42-xyz")
        print("3. Packaging trained scikit-learn model 'model.pkl' with runtime 'scikit-learn_1.5'...")
        print("4. Publishing model asset to deployment space...")
        print("5. Creating online deployment 'credit-card-approval-deployment'...")
        print("6. Generating deployment scoring endpoint...")
        print("\nMock Endpoint URL: https://us-south.ml.cloud.ibm.com/ml/v4/deployments/credit-card-approval-deployment/predictions")
        print("Deployment Status: SUCCESS (Simulated)")
        return
        
    print(f"Status: WML Credentials detected. Running LIVE deployment to {wml_url}...")
    try:
        from ibm_watson_machine_learning import APIClient
        
        wml_credentials = {
            "url": wml_url,
            "apikey": apikey
        }
        
        # Initialize client
        client = APIClient(wml_credentials)
        client.set.default_space(space_id)
        print(" WML Client authenticated and space set.")
        
        # Load best model metadata
        with open('model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        model_object = model_data['model']
        model_name = model_data['model_name']
        
        # Metadata for publishing the model
        sofware_spec_uid = client.software_specifications.get_id_by_name("runtime-24.1-py3.11")
        if not sofware_spec_uid:
            sofware_spec_uid = client.software_specifications.get_id_by_name("default_py3.10")
            
        metadata = {
            client.repository.ModelMetaNames.NAME: f"Credit_Card_Approval_{model_name}",
            client.repository.ModelMetaNames.TYPE: "scikit-learn_1.3",
            client.repository.ModelMetaNames.SOFTWARE_SPEC_UID: sofware_spec_uid
        }
        
        print("Publishing model asset to Watson ML Repository...")
        published_model = client.repository.store_model(
            model=model_object,
            meta_props=metadata,
            training_data=None
        )
        
        model_uid = client.repository.get_model_id(published_model)
        print(f" Model published. Asset ID: {model_uid}")
        
        # Deploy model
        print("Creating online deployment (scoring endpoint)...")
        deploy_meta = {
            client.deployments.ConfigurationMetaNames.NAME: "Credit_Card_Approval_Online_Scoring",
            client.deployments.ConfigurationMetaNames.ONLINE: {}
        }
        
        deployment = client.deployments.create(
            artifact_uid=model_uid,
            meta_props=deploy_meta
        )
        
        deployment_uid = client.deployments.get_uid(deployment)
        scoring_endpoint = client.deployments.get_scoring_href(deployment)
        
        print(f"\nDeployment Status: SUCCESS (Live)")
        print(f"Deployment UID: {deployment_uid}")
        print(f"Scoring Endpoint URL: {scoring_endpoint}")
        
    except Exception as e:
        print(f"\nDeployment Status: FAILED")
        print(f"Error during WML deployment: {str(e)}")
        print("Ensure your WML instance is active and space_id / apikey are correct.")

if __name__ == '__main__':
    deploy_model_to_wml()
