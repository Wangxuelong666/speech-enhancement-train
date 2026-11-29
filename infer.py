import os
import shutil
import torch
import soundfile as sf
from tqdm import tqdm
from omegaconf import OmegaConf
from models.gtcrn_end2end import GTCRN as Model
# from models.gtcrn_end2end_half import GTCRN_Half as Model
# from models.gtcrn_end2end_7_2 import GTCRN as Model
# from models.gtcrn_end2end_7_5 import GTCRN_TLS as Model
# from models.gtcrn_end2end_stream256 import GTCRN as Model
# from models.gtcrn_end2end_crossband import GTCRN as Model
# from models.gtcrn_end2end_half_bs import GTCRN_Half as Model #our best
# from models.gtcrn_end2end_skip import GTCRN as Model
# from models.gtcrn_end2end_learnable import GTCRN as Model
# from models.gtcrn_end2end_tvconv import GTCRN_TVConv as Model
def main(args):
    cfg_infer = OmegaConf.load(args.config)
    cfg_network = OmegaConf.load(cfg_infer.network.config)

    noisy_folder = cfg_infer.test_dataset.noisy_dir
    clean_folder = cfg_infer.test_dataset.clean_dir
    enh_folder = cfg_infer.network.enh_folder
    os.makedirs(enh_folder, exist_ok=True)

    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cpu')
    model = Model(**cfg_network['network_config']).to(device)
    checkpoint = torch.load(cfg_infer.network.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.eval()

    noisy_wavs = sorted(list(filter(lambda x: x.endswith("wav"), os.listdir(noisy_folder))))

    inf_scp_list = []
    ref_scp_list = []
    for wav_name in tqdm(noisy_wavs):
        noisy, fs = sf.read(os.path.join(noisy_folder, wav_name), dtype='float32')

        input = torch.FloatTensor(noisy).unsqueeze(0).to(device)
        with torch.inference_mode():
            output = model(input)
        enhanced = output.cpu().detach().numpy().squeeze()

        uid = wav_name.split(".wav")[0]
        enh_path = os.path.join(enh_folder, uid + f"_enh.wav")
        ref_path = os.path.join(clean_folder, wav_name)

        inf_scp_list.append([uid, enh_path])
        ref_scp_list.append([uid, ref_path])

        sf.write(enh_path, enhanced, fs)

    # Save paths into scp file for evaluation
    with open(os.path.join(enh_folder, "inf.scp"), "w") as f:
        for uid, audio_path in inf_scp_list:
            f.write(f"{uid} {audio_path}\n")

    with open(os.path.join(enh_folder, "ref.scp"), "w") as f:
        for uid, audio_path in ref_scp_list:
            f.write(f"{uid} {audio_path}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('-C', '--config', default='configs/cfg_infer.yaml')
    parser.add_argument('-D', '--device', default='0', help='Index of the gpu device')

    args = parser.parse_args()
    main(args)
