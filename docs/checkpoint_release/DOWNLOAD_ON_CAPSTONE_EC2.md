# Step 1: download the checkpoints onto the Capstone EC2 instance

You do **not** need AWS or S3 access. The private download script carries temporary signed links (HTTPS).

## 1.1 Receive the script
Aditi sends you `download_sae_checkpoints_valid_until_<YYYYMMDDTHHMMZ>.sh` by direct message or email. The UTC
expiry time is in the file name and on its first lines. **Start the download before it expires.** A download that
has already started finishes even after expiry; for a later resume you need a fresh script.

## 1.2 Copy it from your laptop to the Capstone instance
On **your laptop** (macOS, Linux or Windows PowerShell), in the folder where you saved the script:
```bash
scp -i ~/path/to/capstone-key.pem download_sae_checkpoints_valid_until_*.sh ubuntu@<CAPSTONE_EC2_PUBLIC_DNS>:~/
```
Use the key and host you normally use for the Capstone instance; with an `~/.ssh/config` alias: `scp download_*.sh <alias>:~/`.
In VS Code Remote-SSH you can instead drag the file into the Explorer of the remote window.

## 1.3 Check disk space and start a persistent session
```bash
ssh -i ~/path/to/capstone-key.pem ubuntu@<CAPSTONE_EC2_PUBLIC_DNS>
df -h ~            # need about 20 GB free to download; about 40 GB if you also extract (VERIFY.md, step 2.2)
tmux new -s sae    # keeps the download running if your SSH connection drops (reattach: tmux attach -t sae)
```
If space is short, download to a larger attached volume (`cd /path/to/volume`). Do **not** download inside the repository.

## 1.4 Run it
```bash
mkdir -p ~/sae_checkpoints && cd ~/sae_checkpoints
bash ~/download_sae_checkpoints_valid_until_*.sh
```
* It downloads 11 archives and 12 metadata files into `./sae_release/` (19.6 GB; usually a few minutes inside AWS).
* It retries automatically. **If it is interrupted, run the same command again**: finished files are skipped and
  partial files resume.
* At the end it checks every archive's SHA-256 and must print `ALL ARCHIVES VERIFIED (11/11)`.
* `HTTP 403` or `FAILED ... expired link` means the links expired: ask Aditi for a fresh script and rerun in the same folder.

## 1.5 Afterwards
Delete the script, since it holds the links: `rm ~/download_sae_checkpoints_valid_until_*.sh`. Continue with [VERIFY.md](VERIFY.md).
