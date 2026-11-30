// Core ML bridge for the ANE FFN co-processor: load compiled FFN models, run one with caller-owned
// f16 buffers (x and y are (1, C, 1, T) channel-major). Manual retain/release (-fno-objc-arc).
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

void *ane_model_load(const char *path) {
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        MLModelConfiguration *cfg = [[[MLModelConfiguration alloc] init] autorelease];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError *err = nil;
        MLModel *m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if (!m) { fprintf(stderr, "[ane] load %s failed: %s\n", path, err ? [[err localizedDescription] UTF8String] : "?"); return NULL; }
        return (void *)[m retain];
    }
}

void ane_model_free(void *m) { if (m) [(MLModel *)m release]; }

static MLMultiArray *wrap(void *ptr, uint32_t c, uint32_t t) {
    NSError *err = nil;
    MLMultiArray *a = [[MLMultiArray alloc] initWithDataPointer:ptr
        shape:@[@1, @(c), @1, @(t)] dataType:MLMultiArrayDataTypeFloat16
        strides:@[@(c * t), @(t), @(t), @1] deallocator:nil error:&err];
    return [a autorelease];
}

// y = model(x). x_ptr/y_ptr: c*t halves each. Returns false on failure (y untouched).
bool ane_model_predict(void *m, void *x_ptr, void *y_ptr, uint32_t c_in, uint32_t c_out, uint32_t t) {
    @autoreleasepool {
        NSError *err = nil;
        MLMultiArray *x = wrap(x_ptr, c_in, t), *yb = wrap(y_ptr, c_out, t);
        if (!x || !yb) return false;
        MLDictionaryFeatureProvider *in = [[[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"x": [MLFeatureValue featureValueWithMultiArray:x]} error:&err] autorelease];
        if (!in) return false;
        MLPredictionOptions *opt = [[[MLPredictionOptions alloc] init] autorelease];
        opt.outputBackings = @{@"y": yb};
        id<MLFeatureProvider> out = [(MLModel *)m predictionFromFeatures:in options:opt error:&err];
        if (!out) { fprintf(stderr, "[ane] predict failed: %s\n", err ? [[err localizedDescription] UTF8String] : "?"); return false; }
        MLMultiArray *y = [[out featureValueForName:@"y"] multiArrayValue];
        if (!y) return false;
        if (y.dataPointer != y_ptr) {  // Core ML returned its own array: copy (converting if needed)
            if (y.dataType == MLMultiArrayDataTypeFloat16 && y.count == (NSInteger)c_out * t) {
                [y getBytesWithHandler:^(const void *bytes, NSInteger size) { memcpy(y_ptr, bytes, (size_t)c_out * t * 2); }];
            } else {
                __fp16 *dst = (__fp16 *)y_ptr;
                for (NSInteger i = 0; i < (NSInteger)c_out * t; i++) dst[i] = (__fp16)[y[i] floatValue];
            }
        }
        return true;
    }
}
