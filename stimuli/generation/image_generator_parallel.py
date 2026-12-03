# -*- coding: utf-8 -*-
"""
Created on Mon Jan 13 15:37:10 2025

@author: Kerri
"""

#### TO AVOID COMPATIBILITY ISSUES USE PYTHON 3.8 AND PSYCHOPY 2022.2.5 ####

# 4/11/2025: switched to API interface to avoid issues with website changing its code
# 6/17/25: created own API key, using GPT instead of Bing images to avoid website code changes

#### TO AVOID COMPATIBILITY ISSUES USE PYTHON 3.8 AND PSYCHOPY 2022.2.5 ####

#pip install psychopy==2022.2.5
#pip install selenium

import os
import pandas as pd
from openai import OpenAI
import base64
from dotenv import load_dotenv
import concurrent.futures
import glob
load_dotenv()


#openai.api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Define the directory where the participant data will be stored
#user = getpass.getuser()
directory = r'./5Levels'
output_folder = './images'

def generate_and_save_image(prompt_info):
    index, data_row = prompt_info
    try:
        prompt = data_row.iloc['prompt']
        emotion = data_row['emotion']
        ethnicity = data_row['ethnicity']
        gender = data_row['gender']
        age = data_row['age']


        #generate image using openAI API

        print(f"CONTENT of row {index}:\n{data_row}")
        print(f"COLUMN labels for this row: {data_row.index.tolist()}")
        response = client.images.generate(
            model="gpt-image-1",
            prompt=prompt,
            n=1,
            size="1024x1024",
            response_format="b64_json"
        )
        img_data = base64.b64decode(response.data[0].b64_json)
        file_path = os.path.join(output_folder, f"{emotion}_{ethnicity}_{gender}_{age}.png")
        with open(file_path, 'wb') as handler:
            handler.write(img_data)
        return f"Success: image {index+1} saved to {file_path}"
    except Exception as e:
        return f"Error generate image {index+1} for prompt '{data_row.iloc['prompt']}...': {e}"
    

print("Searching for prompt files...")
#search_query = os.path.join(directory, '*_prompt_list.csv')
prompt_files_path = os.path.join(directory, '*_prompt_items.csv')
prompt_files_to_process = glob.glob(prompt_files_path)
#prompt_files_to_process = glob.glob(search_query)

if not prompt_files_to_process:
    print("No prompt files found")
else:
    print(f"Found {len(prompt_files_to_process)} files to process. Concatenating prompts...")
    list_of_merged_dfs = []

    for prompt_list_path in prompt_files_to_process:
        filename = os.path.basename(prompt_list_path)
        base_name=filename[:-len('_prompt_list.csv')]


        prompt_items_path = os.path.join(directory, f"{base_name}prompt_items.csv")
        print(f"Checking path: {prompt_items_path}")
        if os.path.exists(prompt_items_path):
            print(f"Found match for: {base_name}")

            prompts_df = pd.read_csv(prompt_list_path, header=None, names = ['prompts'])
            #prompts_df.columns = ['prompt']

            items_df = pd.read_csv(prompt_items_path, names = ['age','gender','ethnicity','emotion'])
            #items_df.columns = ['age', 'gender', 'ethnicity', 'emotion']


            merged_df = pd.concat([prompts_df, items_df], axis=1)
            list_of_merged_dfs.append(merged_df)
        else:
            print(f"Skipping '{prompt_list_path}' because its corresponding items file was not found.")

    if not list_of_merged_dfs:
        print("Error: No valid pairs of prompt and item files found.")
    else:
        # combine the lists of dataframes into a single master dataframe for each type
        master_df = pd.concat(list_of_merged_dfs, ignore_index=True)

        #print(f"\nDEBUG: Columns found from item files: {list_of_merged_dfs.columns.to_list()}")

        #master_df.columns = [['prompt'] + re.sub(r'[^a-zA-Z0-9]', '', str(col)).lower() for col in master_df.columns[1:]]

        #print(f"\nDEBUG: Cleaned Columns found from item files: {list_of_merged_dfs.columns.to_list()}")

        # Extract the final list of prompts to process
        #prompts_to_process: list[str] = list_of_merged_dfs.iloc[:,0].astype(str).tolist()

        # Create the single output folder for images
        os.makedirs(output_folder, exist_ok=True)

        # print(f"Starting parallel generatino of {len(prompts_to_process)} total images...")

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            tasks = [executor.submit(generate_and_save_image, row_info) for row_info in enumerate(master_df.iterrows())]

            for future in concurrent.futures.as_completed(tasks):
                print(f" -> {future.result()}")
        # print(f"Printing sequential generation of {len(prompts_to_process)} total images")
        # for index, prompt in enumerate(prompts_to_process):
        #     result = generate_and_save_image((index, prompt), list_of_merged_dfs)
        #     print(f" -> {result}")
        print("\nAll tasks are complete.")