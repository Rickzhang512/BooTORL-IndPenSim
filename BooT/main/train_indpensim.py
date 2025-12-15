# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
IndPenSim 数据集专用训练脚本
用于在 IndPenSim（青霉素发酵）数据上训练 BooT 模型
"""

import os
import sys
import json
import time
import logging
import argparse
import warnings
import random

import numpy as np
import pandas as pd
import torch
from argparse import Namespace

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from utils import IndPenSimDiscretizedDataset, Trainer, Timer
from model import GPT


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(exp_name, output_dir, log_level=logging.DEBUG):
    log_file_name = os.path.join(output_dir, f"{exp_name}.log")
    log_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s:: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    ch = logging.StreamHandler()
    ch.setLevel(log_level)
    ch.setFormatter(log_formatter)
    
    fh = logging.FileHandler(log_file_name, mode="w")
    fh.setLevel(log_level)
    fh.setFormatter(log_formatter)
    
    logger = logging.getLogger("IndPenSim_BooT")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(ch)
    logger.addHandler(fh)
    logger.propagate = False
    
    return logger


def to(xs, device):
    return [x.to(device) for x in xs]


def parse_args():
    parser = argparse.ArgumentParser(description='Train BooT on IndPenSim dataset')
    
    # Data
    parser.add_argument('--data_path', type=str, 
                        default='Mendeley_data/100_Batches_IndPenSim_V3.csv',
                        help='Path to IndPenSim CSV file')
    parser.add_argument('--output_dir', type=str, default='./logs/indpensim/',
                        help='Output directory for logs and checkpoints')
    
    # Sequence Configuration
    parser.add_argument('--sequence_length', type=int, default=10,
                        help='Context sequence length')
    parser.add_argument('--max_path_length', type=int, default=1500,
                        help='Maximum trajectory length (IndPenSim trajectories are long)')
    parser.add_argument('--discount', type=float, default=0.99,
                        help='Discount factor for returns')
    parser.add_argument('--termination_penalty', type=float, default=None,
                        help='Penalty for terminal states (None = no penalty)')
    
    # Model Configuration
    parser.add_argument('--n_bins', type=int, default=100,
                        help='Number of discretization bins')
    parser.add_argument('--n_layer', type=int, default=4,
                        help='Number of transformer layers')
    parser.add_argument('--n_head', type=int, default=4,
                        help='Number of attention heads')
    parser.add_argument('--n_embd', type=int, default=32,
                        help='Embedding dimension per head')
    parser.add_argument('--embd_pdrop', type=float, default=0.1,
                        help='Embedding dropout')
    parser.add_argument('--resid_pdrop', type=float, default=0.1,
                        help='Residual dropout')
    parser.add_argument('--attn_pdrop', type=float, default=0.1,
                        help='Attention dropout')
    parser.add_argument('--action_weight', type=float, default=5,
                        help='Loss weight for action prediction')
    parser.add_argument('--reward_weight', type=float, default=1,
                        help='Loss weight for reward prediction')
    parser.add_argument('--value_weight', type=float, default=1,
                        help='Loss weight for value prediction')
    
    # Training Configuration
    parser.add_argument('--n_epochs_ref', type=int, default=50,
                        help='Reference number of epochs (scaled by dataset size)')
    parser.add_argument('--n_saves', type=int, default=10,
                        help='Number of checkpoint saves')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--lr_decay', type=bool, default=True,
                        help='Enable learning rate decay')
    parser.add_argument('--parallel', action='store_true',
                        help='Enable DataParallel')
    parser.add_argument('--with_tqdm', action='store_true', default=True,
                        help='Show progress bar')
    
    # Bootstrap Configuration
    parser.add_argument('--bootstrap', action='store_true', default=True,
                        help='Enable bootstrapping')
    parser.add_argument('--bootstrap_type', type=str, default='once',
                        help='Bootstrap type')
    parser.add_argument('--generation_type', type=str, default='autoregressive',
                        help='Generation type for bootstrapping')
    parser.add_argument('--generation_epoch_thresh', type=float, default=0.4,
                        help='Start bootstrapping after this fraction of epochs')
    parser.add_argument('--generation_len', type=int, default=1,
                        help='Generation length')
    parser.add_argument('--generation_num', type=int, default=1,
                        help='Number of generations')
    parser.add_argument('--generation_confidence_type', type=str, default='ratio',
                        help='Confidence type for generation')
    parser.add_argument('--generation_confidence_factor', type=float, default=0.04,
                        help='Confidence factor for generation')
    parser.add_argument('--generation_real_r', action='store_true', default=False,
                        help='Use real reward for generation')
    parser.add_argument('--generation_real_R', action='store_true', default=False,
                        help='Use real return for generation')
    
    # Misc
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--resume', type=str, default='n',
                        help='Resume from checkpoint (y/n)')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup
    exp_name = f"indpensim_boot_{time.strftime('%m%d_%H%M')}"
    logger = setup_logger(exp_name, args.output_dir)
    set_seed(args.seed)
    
    logger.info("=" * 60)
    logger.info("IndPenSim BooT Training")
    logger.info("=" * 60)
    logger.info(f"Data path: {args.data_path}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Seed: {args.seed}")
    
    # Resume check
    resume_file = os.path.join(args.output_dir, "resume_status.json")
    resume_model_state = os.path.join(args.output_dir, "resume_model_state.pt")
    if args.resume == "y" and os.path.exists(resume_file):
        with open(resume_file, "r") as f:
            resume_status = json.load(f)
        resume_flag = True
        logger.info(f"Resume mode enabled, reading status from file {resume_file}")
        if resume_status["train_finished"]:
            logger.info("Training has finished, exiting task.")
            return
    else:
        resume_flag = False
        logger.info("Resume mode disabled, starting a new task.")
    
    # Load Dataset
    logger.info("Loading IndPenSim dataset...")
    dataset = IndPenSimDiscretizedDataset(
        csv_path=args.data_path,
        n_bins=args.n_bins,
        sequence_length=args.sequence_length,
        discount=args.discount,
        max_path_length=args.max_path_length,
        penalty=args.termination_penalty,
        logger=logger,
    )
    
    # Model Configuration
    obs_dim = dataset.observation_dim
    act_dim = dataset.action_dim
    trans_dim = dataset.joined_dim
    block_size = args.sequence_length * trans_dim - 1
    
    model_config = Namespace(
        vocab_size=args.n_bins,
        block_size=block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd * args.n_head,
        observation_dim=obs_dim,
        action_dim=act_dim,
        transition_dim=trans_dim,
        action_weight=args.action_weight,
        reward_weight=args.reward_weight,
        value_weight=args.value_weight,
        embd_pdrop=args.embd_pdrop,
        resid_pdrop=args.resid_pdrop,
        attn_pdrop=args.attn_pdrop
    )
    
    device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    if args.parallel and torch.cuda.device_count() > 1:
        logger.info(f"Enabling DataParallel with {torch.cuda.device_count()} GPUs")
        model = torch.nn.DataParallel(GPT(model_config)).to(device)
    else:
        model = GPT(model_config).to(device)
    
    param_num = sum(p.numel() for p in model.parameters())
    logger.info(f"Total number of parameters: {param_num:,}")
    
    # Trainer Configuration
    trainer_config = Namespace(
        logger=logger,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        betas=(0.9, 0.95),
        grad_norm_clip=1.0,
        weight_decay=0.1,
        lr_decay=args.lr_decay,
        warmup_tokens=len(dataset) * block_size,
        final_tokens=20 * len(dataset) * block_size,
        num_workers=0,
    )
    trainer = Trainer(trainer_config)
    
    # Calculate epochs
    n_epochs = int(1e6 / len(dataset) * args.n_epochs_ref)
    n_epochs = max(n_epochs, 10)  # At least 10 epochs
    save_interval = max(1, int(n_epochs // args.n_saves))
    save_epochs = [e for e in range(n_epochs) if e % save_interval == 0 or e == n_epochs - 1]
    
    bootstrap_kwargs = {
        "bootstrap": args.bootstrap,
        "bootstrap_type": args.bootstrap_type,
        "generation_type": args.generation_type,
        "generation_epoch_thresh": int(args.generation_epoch_thresh * n_epochs),
        "generation_len": args.generation_len,
        "generation_num": args.generation_num,
        "generation_confidence_type": args.generation_confidence_type,
        "generation_confidence_factor": args.generation_confidence_factor,
        "generation_real_r": args.generation_real_r,
        "generation_real_R": args.generation_real_R,
    }
    
    logger.info(f"Total epochs: {n_epochs} | Total saves: {len(save_epochs)}")
    logger.info(f"Saving model at epochs: {save_epochs}")
    if args.bootstrap:
        logger.info(f"Bootstrapping enabled after epoch {bootstrap_kwargs['generation_epoch_thresh']}")
    
    # Resume processing
    if resume_flag:
        init_epoch = resume_status["current_epoch"] + 1
        info = resume_status["info"]
        trainer.n_epochs = init_epoch
        trainer.n_tokens = resume_status["current_n_tokens"]
        timer = Timer(total_num=(n_epochs - init_epoch))
        model.load_state_dict(torch.load(resume_model_state), strict=True)
    else:
        init_epoch = 0
        info = {}
        timer = Timer(total_num=n_epochs)
    
    # Training loop
    logger.info("Starting training...")
    for epoch in range(init_epoch, n_epochs):
        logger.info(f"Epoch: {epoch:>3d} / {n_epochs:>3d}")
        info_ = trainer.train(model, dataset, with_tqdm=args.with_tqdm, log_freq=100, 
                              bootstrap_kwargs=bootstrap_kwargs)
        
        if epoch in save_epochs:
            model_path = os.path.join(args.output_dir, f'state_{epoch}.pt')
            logger.info(f"Saving model to {model_path}")
            state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(state, model_path)
        
        info[epoch] = info_
        
        if args.resume == "y":
            resume_status = {
                "current_epoch": epoch,
                "current_n_tokens": trainer.n_tokens.item() if hasattr(trainer.n_tokens, 'item') else trainer.n_tokens,
                "train_finished": (epoch == n_epochs - 1),
                "info": info,
            }
            with open(resume_file, "w") as f:
                json.dump(resume_status, f)
            state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(state, resume_model_state)
        
        diff_time, total_time, eta = timer()
        logger.info(f"Time: {diff_time} | Total: {total_time} | ETA: {eta}")
    
    # Save training info
    df = pd.DataFrame.from_dict(info, orient="index").sort_index()
    df.to_csv(os.path.join(args.output_dir, "train_epoch_info.csv"))
    
    # Save final model
    final_model_path = os.path.join(args.output_dir, 'model_final.pt')
    state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save(state, final_model_path)
    
    logger.info("=" * 60)
    logger.info("✅ Training completed!")
    logger.info(f"Final model saved to: {final_model_path}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
