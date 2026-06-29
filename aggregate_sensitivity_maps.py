import argparse
import os

import torch
import torch.nn.functional as F


def load_sensitivity(path, image_size):
    payload = torch.load(path, map_location='cpu')
    sensitivity = payload['sensitivity'] if isinstance(payload, dict) and 'sensitivity' in payload else payload
    if sensitivity.dim() == 4:
        sensitivity = sensitivity.squeeze(0)
    sensitivity = sensitivity.float()
    if sensitivity.shape[-2:] != (image_size, image_size):
        sensitivity = F.interpolate(sensitivity.unsqueeze(0), size=(image_size, image_size),
                                    mode='bilinear', align_corners=False).squeeze(0)
    sensitivity = sensitivity / (sensitivity.mean() + 1e-12)
    return sensitivity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--image_size', type=int, default=384)
    args = parser.parse_args()

    maps = [load_sensitivity(path, args.image_size) for path in args.inputs]
    merged = torch.stack(maps, dim=0).mean(dim=0)
    merged = merged / (merged.mean() + 1e-12)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save({
        'sensitivity': merged,
        'inputs': args.inputs,
        'image_size': args.image_size,
    }, args.output)
    print('Saved merged sensitivity map to {}'.format(args.output))


if __name__ == '__main__':
    main()
