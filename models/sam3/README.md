# Optional: SAM 3 weights

Put `sam3.pt` here to enable SAM 3 as a second, more precise (and slower)
AI model on the Annotate page. See `scripts/download_sam3.py`.

The folder is mounted into the Docker container (see `docker-compose.yml`),
so the 3 GB file is never copied into the image or committed to git.
