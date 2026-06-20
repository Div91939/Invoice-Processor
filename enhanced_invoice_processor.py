# app.py - Enhanced Flask Backend for PDF Invoice Processing (Single + Batch)
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import os
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import traceback
import pandas as pd
import requests
from openai import OpenAI
from pdf2image import convert_from_path
import base64
from io import StringIO
from rapidfuzz import process, fuzz
import zipfile
from pathlib import Path

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['BATCH_FOLDER'] = 'batch_uploads'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max for batch uploads

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['BATCH_FOLDER'], exist_ok=True)

# ============================================================================
#  SAP Invoice Processor Class
# ============================================================================
class SAPInvoiceProcessor:
    def __init__(self, config):
        self.config = config
        api_key = os.environ.get("OPENAI_API_KEY", config['API_KEY'])
        self.client = OpenAI(api_key=api_key)
        
    def clean_csv_text(self, text):
        """Clean GPT CSV output for parsing"""
        text = text.replace("```csv", "").replace("```", "")
        text = text.replace(""", '"').replace(""", '"').replace("'", "'").replace("'", "'")
        return text.strip()
    
    def normalize_text(self, x):
        """Normalize text for fuzzy matching"""
        if pd.isna(x):
            return ""
        s = str(x)
        s = s.replace("\u00A0", " ").replace("\u200B", "")
        s = " ".join(s.strip().split())
        return s.lower()
    
    def get_best_match(self, name, choices, orig_choices, threshold):
        """Get best fuzzy match for a name"""
        key = self.normalize_text(name)
        if not key:
            return None
        choices_norm = [self.normalize_text(c) for c in choices]
        match = process.extractOne(key, choices_norm, scorer=fuzz.token_set_ratio)
        if match and match[1] >= threshold:
            return orig_choices[choices_norm.index(match[0])]
        return None
    
    def step1_pdf_to_sap_format(self, pdf_path):
        """Step 1: Convert PDF directly to SAP format with AI and match GL accounts"""
        print("[STEP 1] Converting PDF directly to SAP format with AI...")
        
        # Load GL mapping
        try:
            gl_df = pd.read_excel(self.config['GL_MAPPING_PATH'])
            gl_text = "\n".join([
                f"{row['G/L Acct Long Text']} -> {row['G/L Account']}" 
                for _, row in gl_df.iterrows()
            ])
        except Exception as e:
            print(f"Warning: Could not load GL mapping: {e}")
            gl_text = "No GL mapping available"
        
        # Convert PDF to images
        print("  Converting PDF to images...")
        try:
            poppler = self.config.get('POPPLER_PATH')
            if poppler:
                images = convert_from_path(pdf_path, poppler_path=poppler)
            else:
                images = convert_from_path(pdf_path)
        except Exception as e:
            print(f"Error converting PDF: {e}")
            raise
            
        image_paths = []
        for i, img in enumerate(images, start=1):
            img_path = os.path.join(os.path.dirname(pdf_path), f"page_{i}.png")
            img.save(img_path, "PNG")
            image_paths.append(img_path)
        
        all_tables = []
        
        # Process each page with GPT - Extract in SAP format directly
        for i, img_path in enumerate(image_paths, start=1):
            print(f"  Processing page {i}...")
            with open(img_path, "rb") as f:
                img_base64 = base64.b64encode(f.read()).decode("utf-8")
            
            prompt = (
                "You are given an image of a financial invoice and a list of GL mapping rules.\n"
                "Extract structured data as CSV in SAP OData format with the following rules:\n"
                "1. First line must be exactly: Field,Value\n"
                "2. Each following line: field name,field value\n"
                "3. Extract ONLY these SAP fields with exact names:\n"
                "   GlAccount, VendorNo, Currency, AmtDoccur, CompCode, DocType, RefDocNo, DocDate, PstngDate\n"
                "4. For CompCode: Extract company name or code. For VendorNo: extract vendor name.\n"
                "5. Use GL mapping below for G/L Account mapping.\n"
                "6. Convert all dates to YYYYMMDD.\n"
                "7. Remove commas/symbols from numbers.\n"
                "8. Output must be valid CSV, no markdown.\n\n"
                f"GL Mapping:\n{gl_text}"
            )
            
            try:
                response = self.client.chat.completions.create(
                    model=self.config['MODEL'],
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_base64}"}}
                            ]
                        }
                    ]
                )
                
                csv_text = self.clean_csv_text(response.choices[0].message.content.strip())
                df = pd.read_csv(StringIO(csv_text), quotechar='"')
                all_tables.append(df)
                print(f"    ✅ Page {i} processed")
            except Exception as e:
                print(f"    ❌ Page {i} failed: {e}")
                print(f"    [DEBUG] GPT Output:\n{csv_text if 'csv_text' in locals() else 'N/A'}")
        
        # Cleanup temp images
        for path in image_paths:
            try:
                os.remove(path)
            except:
                pass
        
        # Merge results into ONE ROW per invoice
        if all_tables:
            pivoted_dfs = []
            for df in all_tables:
                row_df = df.set_index("Field").T
                row_df.reset_index(drop=True, inplace=True)
                pivoted_dfs.append(row_df)
            
            if len(pivoted_dfs) == 1:
                extracted_df = pivoted_dfs[0]
            else:
                combined_data = {}
                all_columns = set()
                
                for df in pivoted_dfs:
                    all_columns.update(df.columns)
                
                for col in all_columns:
                    values = []
                    for df in pivoted_dfs:
                        if col in df.columns:
                            val = df[col].iloc[0] if len(df) > 0 else None
                            if pd.notna(val) and str(val).strip() != '':
                                values.append(val)
                    
                    combined_data[col] = values[0] if values else None
                
                extracted_df = pd.DataFrame([combined_data])
        else:
            extracted_df = pd.DataFrame()
        
        print(f"  ✅ Step 1 completed")
        return extracted_df
    
    def step2_convert_names_to_codes(self, extracted_df):
        """Step 2: Convert vendor names and company names to codes using fuzzy matching"""
        print("[STEP 2] Converting vendor/company names to SAP codes...")
        
        try:
            company_lst = pd.read_excel(self.config['COMPANY_LST_PATH'])
            vendor_lst = pd.read_excel(self.config['VENDOR_LST_PATH'])
            
            if 'VendorNo' in extracted_df.columns:
                print("  Converting vendor names to codes...")
                vendor_names = extracted_df['VendorNo'].tolist()
                vendor_codes = []
                
                for vendor_name in vendor_names:
                    matched_name = self.get_best_match(
                        vendor_name, 
                        vendor_lst["Name"], 
                        vendor_lst["Name"], 
                        self.config['THRESHOLD_VENDOR']
                    )
                    
                    if matched_name:
                        supplier_code = vendor_lst[vendor_lst["Name"] == matched_name]["Supplier"].iloc[0]
                        vendor_codes.append(supplier_code)
                        print(f"    Matched: '{vendor_name}' -> '{matched_name}' -> Code: {supplier_code}")
                    else:
                        vendor_codes.append("UNMATCHED")
                        print(f"    No match found for: '{vendor_name}'")
                
                extracted_df['VendorNo'] = vendor_codes
            
            if 'CompCode' in extracted_df.columns:
                print("  Converting company names to codes...")
                company_names = extracted_df['CompCode'].tolist()
                company_codes = []
                
                for company_name in company_names:
                    matched_name = self.get_best_match(
                        company_name, 
                        company_lst["Company Name"], 
                        company_lst["Company Name"], 
                        self.config['THRESHOLD_COMPANY']
                    )
                    
                    if matched_name:
                        comp_code = company_lst[company_lst["Company Name"] == matched_name]["Company Code"].iloc[0]
                        company_codes.append(comp_code)
                        print(f"    Matched: '{company_name}' -> '{matched_name}' -> Code: {comp_code}")
                    else:
                        company_codes.append("UNMATCHED")
                        print(f"    No match found for: '{company_name}'")
                
                extracted_df['CompCode'] = company_codes
                    
        except Exception as e:
            print(f"    [WARNING] Name-to-code conversion failed: {e}")
        
        print("  ✅ Step 2 completed. Names converted to SAP codes.")
        return extracted_df
    
    def step3_finalize_sap_format(self, df):
        """Step 3: Final cleanup and validation for SAP format"""
        print("[STEP 3] Finalizing SAP format...")
        
        sap_columns = ['GlAccount', 'VendorNo', 'Currency', 'AmtDoccur', 
                      'CompCode', 'DocType', 'RefDocNo', 'DocDate', 'PstngDate']
        
        for col in sap_columns:
            if col not in df.columns:
                df[col] = None
                print(f"    Added missing column: {col}")
        
        df = df[sap_columns]
        
        if 'AmtDoccur' in df.columns:
            df['AmtDoccur'] = df['AmtDoccur'].astype(str).str.replace(r'[^\d.]', '', regex=True)
        
        date_columns = ['DocDate', 'PstngDate']
        for col in date_columns:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace(r'[^\d]', '', regex=True)
        
        if 'PstngDate' in df.columns:
            today_str = datetime.now().strftime('%Y%m%d')
            df['PstngDate'] = df['PstngDate'].fillna(today_str)
            df.loc[df['PstngDate'] == '', 'PstngDate'] = today_str
        
        if 'DocType' in df.columns:
            df['DocType'] = 'KR'
        
        print(f"  ✅ Step 3 completed. SAP format finalized with {len(sap_columns)} columns.")
        return df
    
    def process_sap_workflow(self, pdf_path):
        """Execute complete SAP workflow: PDF → SAP format extraction → Code matching → Final SAP Excel"""
        print(f"🚀 Starting SAP-ready workflow for: {pdf_path}")
        print("=" * 70)
        
        try:
            extracted_df = self.step1_pdf_to_sap_format(pdf_path)
            coded_df = self.step2_convert_names_to_codes(extracted_df)
            sap_df = self.step3_finalize_sap_format(coded_df)
            
            final_excel_path = os.path.splitext(pdf_path)[0] + "_SAP_READY.xlsx"
            sap_df.to_excel(final_excel_path, index=False)
            
            print("=" * 70)
            print("🎉 SAP WORKFLOW COMPLETED SUCCESSFULLY!")
            print(f"📁 SAP-ready file: {final_excel_path}")
            print(f"📊 Data shape: {sap_df.shape}")
            
            if len(sap_df) > 0:
                print("\n📈 DATA SUMMARY:")
                for col in sap_df.columns:
                    value = sap_df[col].iloc[0]
                    print(f"  {col}: {value}")
            
            return final_excel_path, sap_df
            
        except Exception as e:
            print(f"❌ ERROR in SAP workflow: {e}")
            raise e
    
    def send_to_sap(self, sap_df):
        """Send data to SAP via OData"""
        print("[SAP] Sending data to SAP...")
        
        url = self.config['SAP_ODATA_URL']
        auth = self.config['SAP_AUTH']
        
        try:
            if len(sap_df) == 0:
                print("  ❌ No data to send")
                return False
            
            payload = sap_df.iloc[0].to_dict()
            clean_payload = {}
            for key, value in payload.items():
                if pd.notna(value):
                    clean_payload[key] = str(value)
            
            print(f"  📤 Sending payload: {clean_payload}")
            
            token_headers = {
                "x-csrf-token": "fetch",
                "Accept": "application/json"
            }
            token_response = requests.get(url, auth=auth, headers=token_headers, timeout=30)
            csrf_token = token_response.headers.get("x-csrf-token")
            cookies = token_response.cookies
            
            if not csrf_token:
                print("  ❌ Could not fetch CSRF token")
                return False
            
            print("  ✅ CSRF token fetched")
            
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "x-csrf-token": csrf_token
            }
            
            response = requests.post(
                url,
                auth=auth,
                headers=headers,
                cookies=cookies,
                data=json.dumps(clean_payload),
                timeout=60
            )
            
            print(f"  📡 SAP Response: {response.status_code}")
            
            if response.status_code in [200, 201]:
                print("  ✅ Successfully sent to SAP!")
                return True
            else:
                print(f"  ❌ Failed to send to SAP")
                try:
                    error_data = response.json()
                    print(f"  ❌ Error: {error_data}")
                except ValueError:
                    print(f"  ❌ Error: {response.text}")
                return False
                
        except Exception as e:
            print(f"  ❌ Exception: {e}")
            return False

# ============================================================================
# Configuration - UPDATE THESE VALUES
# ============================================================================
CONFIG = {
    'API_KEY': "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",
    'MODEL': "gpt-5-mini",
    
    'POPPLER_PATH': r"C:\\Users\\fourt\\Downloads\\Poppler\\poppler-24.08.0\\Library\\bin",
    
    'GL_MAPPING_PATH': "account_lst.xlsx",
    'COMPANY_LST_PATH': "co_code.xlsx",
    'VENDOR_LST_PATH': "vendor_lst.xlsx",
    
    'SAP_ODATA_URL': "https://vhifsds4ci.hec.incred.com:44300/sap/opu/odata/SAP/ZFS_INVOICE3_COPY_SRV/invoice_fieldsSet",
    'SAP_AUTH': ('FS_TRM4','Fourth@12345'),
    
    'THRESHOLD_COMPANY': 80,
    'THRESHOLD_VENDOR': 80,
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'pdf'

def extract_pdfs_from_folder(folder_path):
    """Extract all PDFs from a folder (including subfolders)"""
    pdf_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if allowed_file(file):
                pdf_files.append(os.path.join(root, file))
    return pdf_files

# ============================================================================
# Routes
# ============================================================================
@app.route('/')
def index():
    """Serve the HTML file"""
    return send_from_directory('.', 'index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle single PDF upload and processing"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        if not allowed_file(file.filename):
            return jsonify({'error': 'Only PDF files are allowed'}), 400
        
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        print(f"📄 Processing file: {file_path}")
        
        processor = SAPInvoiceProcessor(CONFIG)
        final_excel_path, sap_df = processor.process_sap_workflow(file_path)
        
        sap_sent = processor.send_to_sap(sap_df)
        
        invoice_data = sap_df.iloc[0].to_dict() if len(sap_df) > 0 else {}
        clean_invoice_data = {k: (str(v) if pd.notna(v) else "") for k, v in invoice_data.items()}
        
        return jsonify({
            'success': True,
            'message': 'Invoice processed successfully!',
            'invoice_data': clean_invoice_data,
            'excel_file': os.path.basename(final_excel_path),
            'original_filename': file.filename,
            'sap_status': 'success' if sap_sent else 'failed'
        })
        
    except Exception as e:
        error_message = str(e)
        traceback_str = traceback.format_exc()
        print(f"❌ Error processing file: {error_message}")
        print(f"Traceback: {traceback_str}")
        
        return jsonify({
            'error': f'Processing failed: {error_message}',
            'details': traceback_str
        }), 500

@app.route('/upload-batch', methods=['POST'])
def upload_batch():
    """Handle batch upload of multiple PDFs or a folder"""
    try:
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No files selected'}), 400
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_folder = os.path.join(app.config['BATCH_FOLDER'], f"batch_{timestamp}")
        os.makedirs(batch_folder, exist_ok=True)
        
        # Save all uploaded files
        pdf_files = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file_path = os.path.join(batch_folder, filename)
                
                # Handle folder structure from webkitRelativePath
                relative_path = request.form.get(f'webkitRelativePath_{file.filename}', '')
                if relative_path:
                    # Create subdirectories if needed
                    subdir = os.path.dirname(relative_path)
                    if subdir:
                        full_subdir = os.path.join(batch_folder, subdir)
                        os.makedirs(full_subdir, exist_ok=True)
                        file_path = os.path.join(full_subdir, filename)
                
                file.save(file_path)
                pdf_files.append(file_path)
        
        if not pdf_files:
            return jsonify({'error': 'No valid PDF files found'}), 400
        
        print(f"📦 Processing batch of {len(pdf_files)} PDFs...")
        
        # Process each PDF
        processor = SAPInvoiceProcessor(CONFIG)
        results = []
        excel_files = []
        
        for idx, pdf_path in enumerate(pdf_files, 1):
            try:
                print(f"\n{'='*70}")
                print(f"Processing {idx}/{len(pdf_files)}: {os.path.basename(pdf_path)}")
                print(f"{'='*70}")
                
                final_excel_path, sap_df = processor.process_sap_workflow(pdf_path)
                sap_sent = processor.send_to_sap(sap_df)
                
                invoice_data = sap_df.iloc[0].to_dict() if len(sap_df) > 0 else {}
                clean_invoice_data = {k: (str(v) if pd.notna(v) else "") for k, v in invoice_data.items()}
                
                results.append({
                    'success': True,
                    'filename': os.path.basename(pdf_path),
                    'excel_file': os.path.basename(final_excel_path),
                    'invoice_data': clean_invoice_data,
                    'sap_status': 'success' if sap_sent else 'failed'
                })
                
                excel_files.append(final_excel_path)
                
            except Exception as e:
                error_message = str(e)
                print(f"❌ Error processing {os.path.basename(pdf_path)}: {error_message}")
                results.append({
                    'success': False,
                    'filename': os.path.basename(pdf_path),
                    'error': error_message
                })
        
        # Create a zip file with all Excel files
        zip_filename = f"batch_{timestamp}_results.zip"
        zip_path = os.path.join(batch_folder, zip_filename)
        
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for excel_file in excel_files:
                if os.path.exists(excel_file):
                    zipf.write(excel_file, os.path.basename(excel_file))
        
        success_count = sum(1 for r in results if r.get('success', False))
        
        return jsonify({
            'success': True,
            'message': f'Batch processing completed! {success_count}/{len(pdf_files)} successful',
            'total_files': len(pdf_files),
            'successful': success_count,
            'failed': len(pdf_files) - success_count,
            'results': results,
            'zip_file': zip_filename,
            'batch_id': f"batch_{timestamp}"
        })
        
    except Exception as e:
        error_message = str(e)
        traceback_str = traceback.format_exc()
        print(f"❌ Error in batch processing: {error_message}")
        print(f"Traceback: {traceback_str}")
        
        return jsonify({
            'error': f'Batch processing failed: {error_message}',
            'details': traceback_str
        }), 500

@app.route('/download/<filename>')
def download_file(filename):
    """Download generated Excel file"""
    try:
        # Check in uploads folder
        direct_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if os.path.exists(direct_path):
            return send_file(direct_path, as_attachment=True, download_name=filename)

        # Check in uploads folder with suffix
        for f in os.listdir(app.config['UPLOAD_FOLDER']):
            if f.endswith('_SAP_READY.xlsx') and filename in f:
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], f)
                return send_file(file_path, as_attachment=True, download_name=os.path.basename(file_path))
        
        return jsonify({'error': 'File not found'}), 404
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download-batch/<batch_id>/<filename>')
def download_batch_file(batch_id, filename):
    """Download batch result zip file"""
    try:
        batch_folder = os.path.join(app.config['BATCH_FOLDER'], batch_id)
        file_path = os.path.join(batch_folder, filename)
        
        if os.path.exists(file_path):
            return send_file(file_path, as_attachment=True, download_name=filename)
        else:
            return jsonify({'error': 'File not found'}), 404
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'config_status': {
            'openai_configured': bool(os.environ.get("OPENAI_API_KEY") or (CONFIG['API_KEY'] and CONFIG['API_KEY'] != "YOUR_OPENAI_API_KEY")),
            'sap_configured': CONFIG['SAP_AUTH'] != (),
            'upload_folder': os.path.exists(app.config['UPLOAD_FOLDER']),
            'batch_folder': os.path.exists(app.config['BATCH_FOLDER'])
        }
    })

# Error handlers
@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 100MB for batch uploads.'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("🚀 Starting Enhanced Flask PDF Invoice Processor...")
    print("=" * 70)
    print("📋 Configuration Check:")
    print(f"   OpenAI API Key: {'✅' if (os.environ.get('OPENAI_API_KEY') or CONFIG['API_KEY'] != 'YOUR_OPENAI_API_KEY') else '❌'}")
    print(f"   SAP Auth: {'✅' if CONFIG['SAP_AUTH'] != () else '❌'}")
    print(f"   Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"   Batch folder: {app.config['BATCH_FOLDER']}")
    
    required_files = {
        'GL_MAPPING_PATH': 'GL Account mapping',
        'COMPANY_LST_PATH': 'Company codes',
        'VENDOR_LST_PATH': 'Vendor codes'
    }
    for key, description in required_files.items():
        path = CONFIG[key]
        status = '✅ Found' if os.path.exists(path) else '❌ Missing'
        print(f"   {description}: {status} ({path})")
    
    print("\n🌐 Server running at: http://localhost:5000")
    print("📁 Features:")
    print("   ✅ Single PDF upload")
    print("   ✅ Batch PDF upload (multiple files)")
    print("   ✅ Folder upload (with subfolder support)")
    print("   ✅ Individual Excel files per invoice")
    print("   ✅ Batch results packaged as ZIP")
    print("=" * 70)
    
    app.run(debug=True, host='0.0.0.0', port=5000)