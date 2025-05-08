#!/bin/bash

REPO_PATH="/users/asaraf8/final-gaussian/cv-gaussian-splat"  #change based on oscar path
cd "$REPO_PATH"

while true; do
    echo "Saving and pushing at $(date)"
    git add .
    git commit -m "Auto save $(date)" || true
    git push 
    sleep 1800  
done

#call using bash auto_git_push.sh
