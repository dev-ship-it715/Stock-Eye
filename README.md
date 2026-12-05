# GTF Eye — Easy Setup Guide

## How to put this online for free (updates every day automatically)
1. Unzip this folder.
2. Go to https://github.com/new and create a new **Public** repository (name it `gtf-eye`).
3. Upload all files from this folder into that repository (`index.html`, `requirements.txt`, `README.md`, `scripts/`, and `.github/`).
   - *Note for phone users:* If `.github` does not show up when uploading, tap **Add file -> Create new file**, type `.github/workflows/update-stocks.yml`, and paste the text from that file.
4. Go to **Settings -> Pages**, choose **Deploy from a branch** (`main` / `/ (root)`), and tap **Save**.
5. Go to **Actions -> Update Nifty 500 GTF Eye Data** and tap **Run workflow**.
6. Open your website link (shown under **Settings -> Pages**). It will automatically update all 500 Nifty stocks every weekday at 3:45 PM IST!
