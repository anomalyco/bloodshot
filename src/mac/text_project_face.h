// Resolve file and installed collection descriptors before the project opens its Metal shell.
// Collection paths are never registered or handed to Metal: a file spec selects member zero.
#ifndef BLOODSHOT_TEXT_PROJECT_FACE_H
#define BLOODSHOT_TEXT_PROJECT_FACE_H

#import <CommonCrypto/CommonDigest.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>

static bool font_file_matches(NSURL *url, NSString *sha, bool collection) {
    if (sha.length != 2 * CC_SHA256_DIGEST_LENGTH) return false;
    NSData *data = [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:nil];
    if (data.length < 12 || data.length > (128u << 20)) return false;
    if (collection && memcmp(data.bytes, "ttcf", 4)) return false;
    uint8_t bytes[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes, (CC_LONG)data.length, bytes);
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(bytes); i++) {
        if ([sha characterAtIndex:2 * i] != hex[bytes[i] >> 4] ||
            [sha characterAtIndex:2 * i + 1] != hex[bytes[i] & 15]) return false;
    }
    return true;
}

// Mirror metal_mac.m's mandatory-key queries at FontSpec's default weight. Require
// an exact PostScript match independently; a family hit must not shadow it.
static bool metal_matches_member(NSString *member, NSURL *url, CFStringRef attribute) {
    NSString *key = (__bridge NSString *)attribute;
    bool family = attribute == kCTFontFamilyNameAttribute;
    NSMutableDictionary *attrs = [@{key: member} mutableCopy];
    if (family) attrs[(__bridge NSString *)kCTFontTraitsAttribute] = @{(__bridge NSString *)kCTFontWeightTrait: @0.0};
    CTFontDescriptorRef want = CTFontDescriptorCreateWithAttributes((__bridge CFDictionaryRef)attrs);
    if (!want) return false;
    CTFontDescriptorRef match = CTFontDescriptorCreateMatchingFontDescriptor(
        want, (__bridge CFSetRef)[NSSet setWithObject:key]
    );
    CFRelease(want);
    if (!match) return family;
    CTFontRef font = CTFontCreateWithFontDescriptor(match, 12, NULL);
    CFRelease(match);
    if (!font) return false;
    NSString *name = CFBridgingRelease(CTFontCopyPostScriptName(font));
    NSURL *file = CFBridgingRelease(CTFontCopyAttribute(font, kCTFontURLAttribute));
    CFRelease(font);
    return [name isEqual:member] && [file isEqual:url];
}

static NSString *project_face_descriptor(NSURL *url, NSString *member, NSString *sha, id *out) {
    if (member) {
        if (!metal_matches_member(member, url, kCTFontNameAttribute) ||
            !metal_matches_member(member, url, kCTFontFamilyNameAttribute)) {
            return @"installed Metal lookup does not select this exact collection member";
        }
        if (!font_file_matches(url, sha, true)) return @"font collection changed or SHA-256 mismatch";
    } else if (sha && !font_file_matches(url, sha, false)) {
        return @"font SHA-256 mismatch";
    }
    NSArray *faces = CFBridgingRelease(CTFontManagerCreateFontDescriptorsFromURL((__bridge CFURLRef)url));
    id desc = nil;
    if (member) {
        for (id candidate in faces) {
            NSString *name = CFBridgingRelease(CTFontDescriptorCopyAttribute(
                (__bridge CTFontDescriptorRef)candidate, kCTFontNameAttribute
            ));
            if (![name isEqual:member]) continue;
            if (desc) return @"ambiguous PostScript name in font collection";
            desc = candidate;
        }
        if (!desc) return @"missing PostScript name in font collection";
    } else {
        if (faces.count != 1) return @"expected a readable .otf or .ttf with exactly one face";
        desc = faces.firstObject;
    }
    CTFontRef font = CTFontCreateWithFontDescriptor((__bridge CTFontDescriptorRef)desc, 12, NULL);
    if (!font) return @"cannot open font";
    NSArray *axes = CFBridgingRelease(CTFontCopyVariationAxes(font));
    NSData *fvar = member ? CFBridgingRelease(CTFontCopyTable(font, kCTFontTableFvar, kCTFontTableOptionNoOptions)) : nil;
    CFRelease(font);
    if (axes.count || fvar) return @"variable fonts are not supported; choose a static face";
    *out = desc;
    return nil;
}

#endif
