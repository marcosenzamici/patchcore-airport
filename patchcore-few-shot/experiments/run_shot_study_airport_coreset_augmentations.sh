# airport dataset
 
export CUDA_VISIBLE_DEVICES=0
 
python scripts/few_shot_training_airport.py --backbone antialiased_wide_resnet50_2 --dataset airport --augment True --number-transforms 8 --k-shots 1 3 5 10 15 20 30 --batch-size 4 4 4 1 1 1 1 --coreset-ratio 12544
 
#python scripts/few_shot_training_airport.py --backbone antialiased_wide_resnet50_2 --dataset airport --augment True --number-transforms 16 --k-shots 1 3 5 10  --batch-size 4 4 4 1 --coreset-ratio 0.25  
 
#python scripts/few_shot_training_airport.py --backbone antialiased_wide_resnet50_2 --dataset airport --augment True --number-transforms 16 --k-shots 1 3 5 10  --batch-size 4 4 4 1  --coreset-ratio 0.1
