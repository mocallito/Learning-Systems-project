import time
import argparse
import pipeline
from dataloaders_new import TrainDataLoader
import dataset
from utils import svd_orthogonalization, close_logger, init_logging, normalize_augment
from train_common import resume_training, lr_scheduler, log_train_psnr, \
					validate_and_log, save_model_checkpoint

def main(**args):
    #dataset_val = dataset.ValDataset(valsetdir=args['valset_dir'], gray_mode=False)
    '''
    loader_train = TrainDataLoader(batch_size=args['batch_size'],\
									file_root=args['trainset_dir'],\
									sequence_length=args['temp_patch_size'],\
									crop_size=args['patch_size'],\
									#epoch_size=args['max_number_patches'],\
									random_shuffle=True,\
									temp_stride=3)
    '''
    loader_train = dataset.TrainDataset(valsetdir=args['trainset_dir'], gray_mode=False)
    num_minibatches = int(args['max_number_patches']//args['batch_size'])
    ctrl_fr_idx = (args['temp_patch_size'] - 1) // 2

    # Create model
    #model = pipeline.NovelCalibrationModel()
    model = pipeline.AlignmentModule(2)

    # Define loss
    criterion = pipeline.nn.MSELoss(reduction='sum')

    # Optimizer with learning rate lr
    optimizer = pipeline.torch.optim.Adam(model.parameters(), lr=args['lr'])

    # Resume training or start anew
    start_epoch, training_params = resume_training(args, model, optimizer)

    # Training
    start_time = time.time()
    for epoch in range(start_epoch, args['epochs']):
        current_lr, reset_orthog = lr_scheduler(epoch, args)
        if reset_orthog:
            training_params['no_orthog'] = True

        # set learning rate in optimizer
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr
        print('\nlearning rate %f' % current_lr)

        # train

        for i, data in enumerate(loader_train, 0):
            # Pre-training step
            model.train()

            # When optimizer = optim.Optimizer(net.parameters()) we only zero the optim's grads
            optimizer.zero_grad()

            # convert inp to [N, num_frames*C. H, W] in  [0., 1.] from [N, num_frames, C. H, W] in [0., 255.]
            # extract ground truth (central frame)
            #img_train, gt_train = normalize_augment(data[0]['data'], ctrl_fr_idx)

            img_train = data
            gt_train = data
            N, _, H, W = img_train[0].size()
            # Evaluate model and optimize it
            out_train = model(img_train[0], img_train[1], img_train[2])
            print('n23o1')
            # Compute loss
            loss = criterion(gt_train, out_train) / (N*2)
            loss.backward()
            optimizer.step()
            print('no')
            # Result
            if training_params['step'] % args['save_every'] == 0:
                # Apply regularization by orthogonalizing filters
                if not training_params['no_orthog']:
                    model.apply(svd_orthogonalization)
                '''
                # Comput psnr and log
                log_train_psnr(out_train, \
								gt_train, \
								loss, \
								writer, \
								epoch, \
								i, \
								num_minibatches, \
								training_params)
'''
            # update step counter
            training_params['step'] += 1

            # Call to model.eval() to correctly set the BN layers before inference
            model.eval()

            '''
            # Validation and log images
            validate_and_log(
						model_temp=model, \
						dataset_val=dataset_val, \
						valnoisestd=args['val_noiseL'], \
						temp_psz=args['temp_patch_size'], \
						writer=writer, \
						epoch=epoch, \
						lr=current_lr, \
						logger=logger, \
						trainimg=img_train
						)
            # save model and checkpoint
            '''
            training_params['start_epoch'] = epoch + 1

        # Print elapsed time
        elapsed_time = time.time() - start_time
        print('Elapsed time {}'.format(time.strftime("%H:%M:%S", time.gmtime(elapsed_time))))

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train the denoiser")

    #Training parameters
    parser.add_argument("--batch_size", type=int, default=64, 	\
                        help="Training batch size")
    parser.add_argument("--epochs", "--e", type=int, default=80, \
                        help="Number of total training epochs")
    parser.add_argument("--resume_training", "--r", action='store_true',\
                        help="resume training from a previous checkpoint")
    parser.add_argument("--milestone", nargs=2, type=int, default=[50, 60], \
                        help="When to decay learning rate; should be lower than 'epochs'")
    parser.add_argument("--lr", type=float, default=1e-3, \
                        help="Initial learning rate")
    parser.add_argument("--no_orthog", action='store_true',\
                        help="Don't perform orthogonalization as regularization")
    parser.add_argument("--save_every", type=int, default=10,\
                        help="Number of training steps to log psnr and perform \
                        orthogonalization")
    parser.add_argument("--save_every_epochs", type=int, default=5,\
                        help="Number of training epochs to save state")
    parser.add_argument("--noise_ival", nargs=2, type=int, default=[5, 55], \
                        help="Noise training interval")
    parser.add_argument("--val_noiseL", type=float, default=25, \
                        help='noise level used on validation set')
    # Preprocessing parameters
    parser.add_argument("--patch_size", "--p", type=int, default=96, help="Patch size")
    parser.add_argument("--temp_patch_size", "--tp", type=int, default=5, help="Temporal patch size")
    parser.add_argument("--max_number_patches", "--m", type=int, default=256000, \
                        help="Maximum number of patches")
    # Dirs
    parser.add_argument("--log_dir", type=str, default="logs", \
                        help='path of log files')
    parser.add_argument("--trainset_dir", type=str, default=r'C:\Users\SEDANGU\Downloads\noise_davis\JPEGImages\480', \
                        help='path of trainset')
    parser.add_argument("--valset_dir", type=str, default=r'C:\Users\SEDANGU\Downloads\DAVIS\JPEGImages\480p', \
                            help='path of validation set')

    argspar = parser.parse_args()
    print("\n### Training novel calibration model ###")
    print("> Parameters:")
    for p, v in zip(argspar.__dict__.keys(), argspar.__dict__.values()):
        print('\t{}: {}'.format(p, v))
    print('\n')

    main(**vars(argspar))