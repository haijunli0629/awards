# AWARDS
### Automated Workflow for Analysis Ready Data from Satellite imagery
Automatic Workflow for Analysis Ready Data from Satellite imagery (AWARDS) to process a large amount of satellite data with high efficiency. It has been developing to support wall-to-wall satellite data processing, ARD generation.

### Supported satellite data
- Sentinel-2A/2B
- Harmonized Landsat and Sentinel-2 (HLS)

# Data resource
- [Sentinel-2 data on Google Cloud Platform (GCP)](https://console.cloud.google.com/storage/browser/gcp-public-data-sentinel-2)
- SQL query for available tiles in index tables
    - s2 L1C: `bigquery-public-data.cloud_storage_geo_index.sentinel_2_index`
    - s2 L2A: `bigquery-public-data.cloud_storage_geo_index.sentinel_2_sr_index` 
    - for Level-2 query, earlier years' data may not exist in the index and not processed on GCP
 - Python library and client for BigQuery
    - [Authenticating as a service account](https://cloud.google.com/docs/authentication/production)
    - [Pandas-gbq library](https://pandas-gbq.readthedocs.io/en/latest/)

# Download data from GCP via `gsutil`
Google-cloud-sdk and gsutil is required to download S2 images from GCP. An login account is also required when initializing after installation.
- [Install gsutil tools](https://cloud.google.com/storage/docs/gsutil_install#install)
- [Quick start: using the gsutil tools](https://cloud.google.com/storage/docs/quickstart-gsutil)
- Google Auth: [stackoverflow.com/questions/28316451/google-cloud-sdk-gcloud-auth-login-gives-me-an-error](https://stackoverflow.com/questions/28316451/google-cloud-sdk-gcloud-auth-login-gives-me-an-error)
    - `gcloud auth login --no-launch-browser`
- When the `gcloud auth` fails:
    - Use `gsutil config -e` by using API-key.json file
    - How to add a API key: https://cloud.google.com/iam/docs/keys-create-delete
  

# Python environment for module imports
The `PYTHONPATH` environment should be set in `~/.bashrc` for python imports
```bash
# replace the HOME path as needed
export PYTHONPATH="${HOME}/awards/python:$PYTHONPATH"
```

# Conda environment
- All the python scripts are running in a Conda environment of python
  - Create new environment from existed yml config file (recommended)
    ```bash
    # 1. copy the gdal3 yml config file
    cp env.yml tmp.env.yml
    
    # 2. edit the copied file, change the values of settings as needed:
    #    - name: ${env_name}
    #    - prefix: ${full_path_of_the_env}
    
    # 3. create new environment from yml config file
    conda env create --name ${env_name} --file=tmp.env.yml
    ```
  - Alternative installation
    ```bash
    # 1. create env with python3
    conda create -n awards python=3.10
    
    # 2. install packages via conda:
    conda install -y -c defaults -c conda-forge --file requirements.txt
    
    # 3. install packages via pip
    pip install -r requirements.pip.txt
    ```

# Other dependencies
- The following modules of fmask are excluded from 'env.yml' file, and should be installed from source
  - [py-fmask-ext](https://github.com/haijunli0629/py-fmask-ext)
  - [py-fmask-l2a](https://github.com/haijunli0629/py-fmask-l2a)

