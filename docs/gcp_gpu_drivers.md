# Drivers NVIDIA, GRID / vWS y Multi-GPU en GCP

CLARA soporta GPUs heterogéneas en Google Cloud Platform sin duplicar scripts ni romper el cache de engines TensorRT (tanto `src/clara.py` como `src/ball_vballnet.py` incluyen el slug de la GPU en el nombre del archivo `.engine`, por lo que `gs://$BUCKET/modelos/engines/` convive de forma segura entre L4, T4, G4, A100 y H100).

## Perfiles preconfigurados (`GPU_PROFILE` / `--gpu`)

| Perfil | Máquina default | Acelerador GCE | Driver default | Local SSD | NVENC | Imagen OS default |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `l4` *(default)* | `g2-standard-8` (`32` en full match) | integrado | `auto` (Datacenter) | 1 (auto G2) | Sí | `ubuntu-accelerator-2404-amd64-with-nvidia-580` |
| `l4-vws` | `g2-standard-8` | `nvidia-l4-vws` | `grid-vws` | 1 (auto G2) | Sí | `ubuntu-2404-lts-amd64` |
| `t4` | `n1-standard-8` | `nvidia-tesla-t4` | `auto` (Datacenter) | 1 | Sí | `ubuntu-accelerator-2404-amd64-with-nvidia-580` |
| `t4-vws` | `n1-standard-8` | `nvidia-tesla-t4-vws` | `grid-vws` | 1 | Sí | `ubuntu-2404-lts-amd64` |
| `g4-vgpu` | `g4-standard-12` (`6`/`12`/`24`) | integrado (vGPU) | `grid-g4-vgpu` | 0 (boot disk) | Sí | `ubuntu-2404-lts-amd64` |
| `g4` | `g4-standard-48` | integrado (RTX PRO 6000) | `auto` (Datacenter) | 1 | Sí | `ubuntu-accelerator-2404-amd64-with-nvidia-580` |
| `a100` | `a2-highgpu-1g` | integrado | `datacenter` | 1 | No (CPU fallback) | `ubuntu-accelerator-2404-amd64-with-nvidia-580` |
| `h100` | `a3-highgpu-1g` | integrado | `datacenter` | 1 | No (CPU fallback) | `ubuntu-accelerator-2404-amd64-with-nvidia-580` |

## Modos de driver (`GPU_DRIVER_MODE` / `--driver-mode`)

Gestionados por [`scripts/gcp/install_nvidia_driver.sh`](../scripts/gcp/install_nvidia_driver.sh):

1. **`auto`** *(default)*:
   - `g4-standard-6`, `g4-standard-12`, `g4-standard-24` → `grid-g4-vgpu`
   - acelerador `*-vws` (`nvidia-l4-vws`, `nvidia-tesla-t4-vws`, etc.) → `grid-vws`
   - resto (`g2`, `n1+T4`, `g4-standard-48+`, `a2`, `a3`) → `datacenter`
2. **`datacenter`**:
   - Respeta un driver NVIDIA sano preinstalado en la imagen; si falta, instala vía `install_gpu_driver.py` oficial de GCP o respaldo APT (`nvidia-driver-580-server-open`).
3. **`grid-vws`** *(RTX Virtual Workstation)*:
   - Descubre automáticamente el instalador `.run` más reciente en `gs://nvidia-drivers-us-public/GRID/` (o usa `GRID_DRIVER_URI` / `GRID_DRIVER_VERSION`).
   - Configura `options nvidia NVreg_EnableGSPFirmware=0` (desactivable con `GRID_DISABLE_GSP=0`) para evitar bloqueos de GSP en vWS.
   - `launch_match.sh` añade automáticamente `--no-shielded-secure-boot` para cargar el módulo DKMS sin enrolar llaves MOK.
   - Soporta servidor DLS/CLS (`GRID_LICENSE_SERVER=host:7070`) y token NLS (`GRID_TOKEN_GCS=gs://.../client_configuration_token.tok`) en `/etc/nvidia/gridd.conf`.
4. **`grid-g4-vgpu`** *(G4 vGPU fraccional — RTX PRO 6000 Blackwell)*:
   - Descubre automáticamente `NVIDIA-Linux-x86_64-*-grid-gcp.run` en `gs://gce-nvidia-vgpu-drivers/G4_VGPU/`.
   - Usa `LOCAL_SSD_COUNT=0` por defecto y `startup_clara.sh` monta `/mnt/scratch` directamente en el disco del sistema si no hay Local SSD NVMe.

## Manejo automático de NVENC y almacenamiento

- **GPUs sin NVENC en silicio (`A100`, `H100`, `H200`, `B200`, `A30`)**: `startup_clara.sh` detecta el modelo vía `nvidia-smi`, omite la instalación de `libnvidia-encode-*` y ejecuta `video_preprocessor.py` con `--encoder cpu` (`libx264`).
- **Sin Local SSD NVMe**: en lugar de abortar, `startup_clara.sh` crea `/mnt/scratch` en el disco de arranque y registra el espacio libre disponible.

## Ejemplos de uso

### Partido completo con `run_full_match_l4.sh`

```bash
# Default (1x L4 Spot, driver Datacenter)
bash scripts/gcp/run_full_match_l4.sh partido_2026 "gdrive:Volley/partido.mp4"

# L4 con RTX Virtual Workstation (driver GRID de GCP)
bash scripts/gcp/run_full_match_l4.sh partido_2026 --gpu l4-vws

# G4 vGPU fraccional (g4-standard-12, driver G4_VGPU de GCP)
bash scripts/gcp/run_full_match_l4.sh partido_2026 --gpu g4-vgpu

# T4 Spot con versión específica de GRID
bash scripts/gcp/run_full_match_l4.sh partido_2026 --gpu t4-vws --grid-driver-version 570

# A100 Spot (sin NVENC, fallback automático a libx264 en preproc)
bash scripts/gcp/run_full_match_l4.sh partido_2026 --gpu a100
```

### Lanzamiento directo con `launch_match.sh`

```bash
# G4 vGPU 1/8 (g4-standard-6) con URI de driver fijada
BUCKET=mi-bucket GPU_PROFILE=g4-vgpu MACHINE_TYPE=g4-standard-6 \
  GRID_DRIVER_URI=gs://gce-nvidia-vgpu-drivers/G4_VGPU/NVIDIA-Linux-x86_64-570.148.08-grid-gcp.run \
  bash scripts/gcp/launch_match.sh partido_2026 "gdrive:Volley/partido.mp4"

# Prueba en seco del instalador de drivers en cualquier máquina
bash scripts/gcp/install_nvidia_driver.sh --mode auto --machine-type g4-standard-12 --dry-run
bash scripts/gcp/install_nvidia_driver.sh --mode auto --accelerator type=nvidia-l4-vws,count=1 --dry-run
```
