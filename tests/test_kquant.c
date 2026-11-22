/*
 * tests/test_kquant.c: the quantizers of quant/kquant.h write the same bytes
 * as llama.cpp's (ggml_quantize_chunk at 7d7f028) for the same input, with
 * and without importance weights; a tensor quantized on a thread pool gives
 * the same bytes as on one thread; and every type round-trips through
 * davros's own dequantizer (core/gguf_quant.h) with a small error.
 *
 * The golden SHA-256s were made by linking llama.cpp's ggml-base against
 * the same input generator
 * (tests/kquant_gen.h) with tools/kquant_golden.c; the generator uses no
 * libm call so every host makes the same inputs.
 */
#include "test_harness.h"
#include "quant/kquant.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/sha256.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NROW 16
#define NCOL 512

#include "kquant_gen.h"

typedef struct { int trial, type, imatrix; const char *sha; } Golden;

static const Golden g_golden[] = {
    { 0,  2, 0, "38e7166b07a7919d15ddd9361d5ace92f20ee8527334829d7f699fee98e6aa5a" },
    { 0,  2, 1, "b73609732325cf84f028606d525ba9981ed1426693a33ff5abdace7f8637c7fd" },
    { 0,  3, 0, "c91b731b5eef44cbf7d7ae8a1fbd0f6404f3a6b3829103e81e518890ea494234" },
    { 0,  3, 1, "092b6ec64196f4243b6734bbd4b3be4d6beadb9a9797acd077f48b3813e9419f" },
    { 0,  6, 0, "4b09319390f789eb02b6e40d363995f351458c3d348fa2fb3921eb7ac189b703" },
    { 0,  6, 1, "639519aeeb42c3b7838d29e6305d4a1f617882f5e4141041c52f9c7fb1ff41ed" },
    { 0,  7, 0, "c55757b510d40b2e6a7ed5ed05ecdbff6be94a5e64facc81acd4a5a7693e1a72" },
    { 0,  7, 1, "645457b33677d8cd0215829c720ca547807012443fbc367331a092bab5298e9c" },
    { 0,  8, 0, "f7f14858c0eb6a305d1b7c99e168072d0780b48473a916a2c35806ef8203787e" },
    { 0,  8, 1, "f7f14858c0eb6a305d1b7c99e168072d0780b48473a916a2c35806ef8203787e" },
    { 0, 10, 0, "0045368a7824ea98a5ab6d8f2fac2fceb6cb588c0f9b9552f60986870b9a385b" },
    { 0, 10, 1, "8f355d0787c4717a3416571a0d73b7a502c62d19f30b7d24a30b8030f1013161" },
    { 0, 11, 0, "995f062dec00e5de54ccc5910952bd48f6b6e522a3c45673b639f6af806cecd6" },
    { 0, 11, 1, "aed0acfed1c840191b460b4ce73de13f53b96982b00637c3770b26db9fc23e44" },
    { 0, 12, 0, "d0dd8539a9d056f5bcc8e819ed20bc3760bc4fb749750ee5da83a827370c0e78" },
    { 0, 12, 1, "88c96a76c9472faaf49452341f0c45a726bd381311cb044b27ecb30a5d80d921" },
    { 0, 13, 0, "3623f88949a89201ef4a5ae22f4e6f457cbdb20a9433519f5431974f3cde5276" },
    { 0, 13, 1, "9b29a8d4ad741d467a3dfd639183003475a4080955e4418ef59bcf37218d26c2" },
    { 0, 14, 0, "fcfeb66fcb5ef55cf6df5971586330bad764627b9e402f0573bb19103f6c3504" },
    { 0, 14, 1, "4ca371a705f2c345a1bf16eee0b42496620901c1b4d5ac52762c5c0c0b2c4050" },
    { 0,  1, 0, "412fb94db8392930726c127c25e3a0024ec40b4d9c50b499b97d4b13a2eee714" },
    { 0,  1, 1, "412fb94db8392930726c127c25e3a0024ec40b4d9c50b499b97d4b13a2eee714" },
    { 0, 30, 0, "0d28f5f7db855a983bfc12fa8ba751a845447007fffd505d1dba7c9dc39d394e" },
    { 0, 30, 1, "0d28f5f7db855a983bfc12fa8ba751a845447007fffd505d1dba7c9dc39d394e" },
    { 1,  2, 0, "d29cc2830805c94d630667942c4f9e88692c591787f2a5431ba253cc2ea55e3c" },
    { 1,  2, 1, "3e467830e9abae8d3e1419c3d253e7c47d4c7f3bad222ff7c45acbbf77d9c650" },
    { 1,  3, 0, "da3fc51640a293892d9d4dc52dbc1cd0c11bb87d4395eee93192e8600dbd054d" },
    { 1,  3, 1, "950ef0a4b07d00960120c4332d42ab96e3e0ebe1d3edd5fec191fcdefb9b2721" },
    { 1,  6, 0, "befe771672de11984d3e833467dd646c58fd02de37cb8baec125316b017000ea" },
    { 1,  6, 1, "a90a08f98d9078af85fd5cb0e50bbffd4092718794728304e5e990be63789d7d" },
    { 1,  7, 0, "f8c1d19cdfe6e4418d8eb07fef5988be238833a9601938afd0895a8a9f838376" },
    { 1,  7, 1, "2ea36d86dea963f30202627595f8b9c05f60068bc1701f90b588b9a0415d89e1" },
    { 1,  8, 0, "274480f3b085d01d371a01a12784a07b47ea6c9409d2d783bfa14492134ca4d4" },
    { 1,  8, 1, "274480f3b085d01d371a01a12784a07b47ea6c9409d2d783bfa14492134ca4d4" },
    { 1, 10, 0, "b313866bacebce09fddba08aa85ed86e90103ede6b772449b29fed0c3778752c" },
    { 1, 10, 1, "573921a951c327de3d1824cb17ad5ad4f914837f2429a7be964791daab23854c" },
    { 1, 11, 0, "9a14803ab866ac9733c1f593bff7505a73be1850c32ce53ccbe7fb6e093ae4b1" },
    { 1, 11, 1, "bce42e0bde0802c0d5b833ac03996b41bf2a81dbfef2819a458cf940a5f8a63d" },
    { 1, 12, 0, "4be0055ab47ed1286968f4b80f00d63004e39f02c5843a6533ffad26c39d4ca4" },
    { 1, 12, 1, "0ec0f98262aa7727aa6758068451e529f3b4a52314f62fa10355eaabd8b96b10" },
    { 1, 13, 0, "b9da81393d12564c4711cd886df27294b594e067f805803fb4863070fe500794" },
    { 1, 13, 1, "723edad90afd11e409b7f87808edb85169723b47fc78bfbcc4b2184c8142c7f9" },
    { 1, 14, 0, "7e48022c0e26ebc3fa33d0c11068307c7c3ce8129d7556942e35e8bbda256b1f" },
    { 1, 14, 1, "067ff2755e02fc698d35147e0c60466dec55fe253e87174eb820fcd80aa567e3" },
    { 1,  1, 0, "04983414deedfe104b2af24d85999d0eff44340d2bdb72db76f4d824fd96fbd7" },
    { 1,  1, 1, "04983414deedfe104b2af24d85999d0eff44340d2bdb72db76f4d824fd96fbd7" },
    { 1, 30, 0, "30e1ac3d81e4950e42099ad09828448d01ae188ef97edbe291d549e6e63ff300" },
    { 1, 30, 1, "30e1ac3d81e4950e42099ad09828448d01ae188ef97edbe291d549e6e63ff300" },
    { 2,  2, 0, "3a52b9b82c5939de890b656d2a985371b36dec24f2b34ca1fbde5397f1fe4a97" },
    { 2,  2, 1, "9d8d83aa88158975dd92d9a1c027044b5bb972c6f69dcf273f7b0a37b1ef3370" },
    { 2,  3, 0, "0d913b7100500d32a0928408ad6432d36a4f0f12db1a0e1b9bf396e85bb77ad9" },
    { 2,  3, 1, "a373ea7a8b0dce924e8ce64876b6d13ad93cbd0ca1bfcfe55ee3dd39e1621905" },
    { 2,  6, 0, "c3562bb13d2c93b5da76850a115b64802fbb0dbca48789911ee29577c4af4e66" },
    { 2,  6, 1, "10f0bbd8359ac742e9c2c2881c76c92d7596e9f03e4198f1a553d13dbca278db" },
    { 2,  7, 0, "a6211acc98960d7b58615a1a27007e0d592f4e0087e02b84b015d917a734c5e2" },
    { 2,  7, 1, "4daebd886240964382bf648abf3393475c829ed7ee24999286254d926728c7d1" },
    { 2,  8, 0, "70c90507d8dfa547b2a90b3e04462d26eac98025c7af8cb8d31687092b6c29c0" },
    { 2,  8, 1, "70c90507d8dfa547b2a90b3e04462d26eac98025c7af8cb8d31687092b6c29c0" },
    { 2, 10, 0, "13f9bb75b1864174e18ad4fc2bddeb32f4eb48bfc1e8e32f1f1eaa11263210aa" },
    { 2, 10, 1, "91b8827e712268b97eb660f80f2d20adf43c8d7d842d84bbda092781c915560b" },
    { 2, 11, 0, "dc468e805fd601f9a648363d7a7ea8b94d5e89e69ab12dae4fa33c0fe8d28631" },
    { 2, 11, 1, "cc40e0bad66e246c0a74298f28f7576b4421eee1316ef196d7115328c40cf3f6" },
    { 2, 12, 0, "5d8ce8a51a308e0282e180f8c87e498778e25b375ed8417c2663a161ad5e137e" },
    { 2, 12, 1, "52a60ee9ea85464b3f583ff56b79144d769694470c17e02e8648fd850e7c8ec4" },
    { 2, 13, 0, "829a0a19f1b9fae92c8577ada80c3992d3ec7ac200c3d6b118b203dc5d238692" },
    { 2, 13, 1, "3b37aa219a78fed0f94d2533b1c8894d01bcc813fc935721a9bc696d5e40bc84" },
    { 2, 14, 0, "988464914edde62ebd01dbb7a3a509f16d5142cd009df9ca62b11fca5c6e4ba8" },
    { 2, 14, 1, "7d0d504da824452fd60efc793538629afe867046815ac76938e9da87c5a2773a" },
    { 2,  1, 0, "6af9f63f945fbf15f46701316eee82fc62293a9fe8b6052b3209fa55d111e3f7" },
    { 2,  1, 1, "6af9f63f945fbf15f46701316eee82fc62293a9fe8b6052b3209fa55d111e3f7" },
    { 2, 30, 0, "e9867562b5fee6145a521f163e25c2cc3edcde0891af4768dde5a6a06b910716" },
    { 2, 30, 1, "e9867562b5fee6145a521f163e25c2cc3edcde0891af4768dde5a6a06b910716" },
    { 3,  2, 0, "e9aa65c4d2bf2cda2b79a169c1c36467980f08f7d5ce44ea0d1d922212eee47f" },
    { 3,  2, 1, "c7d6181a2918dd95b233e5ecbd6c9e59f93cd7c30624cdd29db387949edee69b" },
    { 3,  3, 0, "c1ff18fb0973821fc290d98e1a8432327d224bfa9d5b40a8d616e2dee1290788" },
    { 3,  3, 1, "6cc1412810a3baf14c8e16c9d2139f1e596047e5fec479dfb2cb48adedabbe4c" },
    { 3,  6, 0, "23eda5b67c525b2482aa97e5f297f42fb2d95bd14b8d0a2bcf91c39af65f9d88" },
    { 3,  6, 1, "4f802917efda7620719ca3f0096320d3769294e09bdf223f11135cce93a8c876" },
    { 3,  7, 0, "0076baa98ece9c5412ef28ef5e9110ad5680ae301929d37586bc567e5f87d284" },
    { 3,  7, 1, "cb4f71de78a92711d49f618521fd1e90ca7ce2dc747b7a71b446852c385952d5" },
    { 3,  8, 0, "8c8b13658c475111012140092ecda228aa5e8268093631c824f41d914cf9fa93" },
    { 3,  8, 1, "8c8b13658c475111012140092ecda228aa5e8268093631c824f41d914cf9fa93" },
    { 3, 10, 0, "dcb86023461d9fd8977dae8f9bf7ab46b7b813c2b8fef68c1fa3004bcb2dc418" },
    { 3, 10, 1, "7ebe801df485d747b24e26acd591bf1d13f149d72823f7ba1404baa635eb16d0" },
    { 3, 11, 0, "7171ee8a85fbb3eeaca1a0520ed95dfd804a5b17ee25cc42d55e0284d98e436d" },
    { 3, 11, 1, "863980d445e0ef10d99ca277900b06c7e5c51686e1ee8d4da4435b71d432e8da" },
    { 3, 12, 0, "3b1833c2253d0ea2c83d39e371f4c28f6631d0ce331106173368c46e60c15830" },
    { 3, 12, 1, "331c8a61bb27a4192d8f814a067c568435c7023618133dcc18f5368448a33825" },
    { 3, 13, 0, "5bb7e9f5fe2efe10312ab666561bbf1d16c5d0291171d7f07648fa8e3ff31f90" },
    { 3, 13, 1, "7d3e3e62cb4646acb645537673a667f31816f766cbad83a7a1200e809a633784" },
    { 3, 14, 0, "5cca87c746e4991ed91301f3c56e2297b081bbe0510fe80f65082cf81e824e6c" },
    { 3, 14, 1, "9f26e3f6c8291f6da6e238ebbefa681c2780b5a5852cda5297f3c63dc7f05f81" },
    { 3,  1, 0, "e4c282029279cc0439652d4ceaf93dae1e6cd04d99140dd8cad25f80d2feb17f" },
    { 3,  1, 1, "e4c282029279cc0439652d4ceaf93dae1e6cd04d99140dd8cad25f80d2feb17f" },
    { 3, 30, 0, "379b6091419689aef6916dfcbd6f3f5a4393233f39ea0272a4c0f06c07d2d4d9" },
    { 3, 30, 1, "379b6091419689aef6916dfcbd6f3f5a4393233f39ea0272a4c0f06c07d2d4d9" },
    { 4,  2, 0, "bf8f140f882cfb779a112ef5783079e2347e00c4c94db9ae3d11fd9c127c89ea" },
    { 4,  2, 1, "a5100ecc60928c406464da7c109504243da44f4968fdf4271f0da4569c2826ce" },
    { 4,  3, 0, "e30585ab07037965b43380908b97d29550c2f9c7e84c12bf1d9d1ff931c1c320" },
    { 4,  3, 1, "4cc9ec38761d599cb0810dd476a72dcb87897a334291164ecc02d92b05443405" },
    { 4,  6, 0, "7d8b7f6f3ad3512a718159f02812745af93f963070096bdf4a5a18cfe7af1223" },
    { 4,  6, 1, "b2b5c31149d0469821de2dda00acabbb7433e2908d318cdd0df620c917d6df12" },
    { 4,  7, 0, "47cff15a4d24126b0bed28f7f0ab3ab302d801d4bd2377101184796cb5a501af" },
    { 4,  7, 1, "f38a1f869237479589683566dcb7c62b92659a8b77987a2e93c34260887d9a2d" },
    { 4,  8, 0, "d456e2649498ca7e071436af239ff4662dc22811607b116e1dbec09070ee7ec4" },
    { 4,  8, 1, "d456e2649498ca7e071436af239ff4662dc22811607b116e1dbec09070ee7ec4" },
    { 4, 10, 0, "fd1d9a0bf6c5bbba4dcbb6f03377b5fed96c412307acf67fd485c856d2cdf634" },
    { 4, 10, 1, "fa396c7f415fc2c9dca36c03b298407cf3f3680bf0f6fd1cbc4399cfc66aa3fb" },
    { 4, 11, 0, "11fc270e0d8ed949e26da0e003052ecab3093ad92cd9d5663326dfea08b82048" },
    { 4, 11, 1, "f7fb9048637aab6b06ac9334fb7b983925ea71ec46995f1ce5b864a0fa6f7e7c" },
    { 4, 12, 0, "3c9c2d49ead6397ac8cb6df4bb464a1c0928e4212d372ea428bc6984e8941f7a" },
    { 4, 12, 1, "84aca00c44a05a97d12c5067b819c70bf1a64f6de873d28f4b6f3d7aa19cf804" },
    { 4, 13, 0, "d2deee594ea58d0d39213e86fb79d2d3a7111376a6a4ce08db50bdb48df41277" },
    { 4, 13, 1, "4e5e497b7fdbbd1fa41c91f8464b25ded508c33b0ed95d94d49187b94b813375" },
    { 4, 14, 0, "b0ef8eb8f26f13ebf9be50b95113f982dfd91dbaa279e15dcc9dbb8f6f3c5b9b" },
    { 4, 14, 1, "7da9f66eb9eff651919439b58702add07a57e2ac84e22088e05f1a53744f2445" },
    { 4,  1, 0, "23a62d5d74de1ccf5fb1db9265ecb6bc694f75bd9bbec4b41ecc42c77e8120f8" },
    { 4,  1, 1, "23a62d5d74de1ccf5fb1db9265ecb6bc694f75bd9bbec4b41ecc42c77e8120f8" },
    { 4, 30, 0, "620f11cd00b116ae583f8455a54f5a8ae5eca2ad9cbab62ee6c16ce4590bf989" },
    { 4, 30, 1, "620f11cd00b116ae583f8455a54f5a8ae5eca2ad9cbab62ee6c16ce4590bf989" },
    { 5,  2, 0, "5a7220473437bf078b7face89e76647dfbab8f195eb4a1a31e6ae5915fd95f4a" },
    { 5,  2, 1, "785924cbd8a8c7421707e8169c64cd5e33f98e99d227e466e52dfe2966ab8d55" },
    { 5,  3, 0, "02fc322fc5bbe6132634028ee1f729a8821ccc4d5c3e7592345935245a57a86a" },
    { 5,  3, 1, "36a1e4dc2fa51da3767612fe47cc01c8cc5c5cde051f0dae566a8ec5003ce410" },
    { 5,  6, 0, "93a75f483bc3080dee5cc50b2f209be2080bb24690bd28c2d6785c0858d9f4e9" },
    { 5,  6, 1, "84a7188b76b5cc1c9a860d325e9e62596c3a5068bf3e4e449fc7d568203eb056" },
    { 5,  7, 0, "c91a64aba606744eb2282825f11936b95e71fec50894053c0fec71ba416a1619" },
    { 5,  7, 1, "6f36c6d0f7076bdcb89dde5572dfd626ac66344f530a7f9602a6aa290863e3b0" },
    { 5,  8, 0, "46d56c57887537ec52dd78c51c97578d60087fd492a73a6e2bf2432747003072" },
    { 5,  8, 1, "46d56c57887537ec52dd78c51c97578d60087fd492a73a6e2bf2432747003072" },
    { 5, 10, 0, "d58ca946ada02b2d3e90153ad7844f70a203158682fb5855f9f952c7b68baffd" },
    { 5, 10, 1, "0c8c8d35e9f41ae04d12b8e56a7c28910ffa17d7b7e53d19dd57179ae12a7492" },
    { 5, 11, 0, "7cf54a65e9aa86236a602f2b2b02c11ec59e4b6b47e9397dbf1895b0ed470c7f" },
    { 5, 11, 1, "9d5ccfafe0e6322d157617ee82c4a78eb3ef69151fb5525ed2a0a0959ae1695a" },
    { 5, 12, 0, "7899a040299e400aa41c4e10ede4b1d1917138cfa5dd7451f2030d1751da4881" },
    { 5, 12, 1, "88f426eb7bf076abc946844df7bde2bc52d552a2d8acb38907f1ac3a7af9fb80" },
    { 5, 13, 0, "d0a54bac0de005317e23c90b74d788710f02df5474c7dcea7cec9a6a536e793e" },
    { 5, 13, 1, "cd0b9f18ae6cb107a306cbbccf76abb9b67d4aba883ef2845cec9cd64e686537" },
    { 5, 14, 0, "f193bf4e82726bcbe1991c0fc5459b33b526ce68f3ae007980cb650bf4b0ef71" },
    { 5, 14, 1, "18972538cfb309775ae2e3bac8998f76ad486e29c598745cba00c3aa1a15e4ab" },
    { 5,  1, 0, "c207b1dcdb4f12e50c7c3e4c689d0a290e9a4a6221f08c1e378bf6d971c32db5" },
    { 5,  1, 1, "c207b1dcdb4f12e50c7c3e4c689d0a290e9a4a6221f08c1e378bf6d971c32db5" },
    { 5, 30, 0, "48c4378d0bd41b8fee5e89fcc2536efc62d0fc6b0f6adf8b886e2813995cd52b" },
    { 5, 30, 1, "48c4378d0bd41b8fee5e89fcc2536efc62d0fc6b0f6adf8b886e2813995cd52b" },
};

static void test_bit_identical_to_llama_cpp(void) {
    float *x = malloc(sizeof(float) * NROW * NCOL), *qw = malloc(sizeof(float) * NCOL);
    unsigned char *q = malloc(NROW * kq_row_size(GGUF_TYPE_F16, NCOL));
    int last_trial = -1, bad = 0;
    for (size_t i = 0; i < sizeof(g_golden) / sizeof(g_golden[0]); i++) {
        const Golden *g = &g_golden[i];
        if (g->trial != last_trial) kqt_fill(g->trial, x, NROW, NCOL, qw);
        last_trial = g->trial;
        size_t n = kq_quantize_rows(g->type, x, q, NROW, NCOL, g->imatrix ? qw : NULL);
        unsigned char d[32];
        char hex[65];
        Sha256 s;
        sha256_init(&s);
        sha256_update(&s, q, n);
        sha256_final(&s, d);
        sha256_to_hex(d, hex);
        if (n != NROW * kq_row_size(g->type, NCOL) || strcmp(hex, g->sha) != 0) {
            printf("  differs from llama.cpp: trial %d %s imatrix %d\n", g->trial,
                   gguf_type_name((GGUFType)g->type), g->imatrix);
            bad++;
        }
    }
    TEST_ASSERT(bad == 0, "every type and trial is bit-identical to llama.cpp");
    free(x);
    free(qw);
    free(q);
}

static const int g_types[] = { GGUF_TYPE_Q4_0, GGUF_TYPE_Q4_1, GGUF_TYPE_Q5_0, GGUF_TYPE_Q5_1,
                               GGUF_TYPE_Q8_0, GGUF_TYPE_Q2_K, GGUF_TYPE_Q3_K, GGUF_TYPE_Q4_K,
                               GGUF_TYPE_Q5_K, GGUF_TYPE_Q6_K, GGUF_TYPE_F16, GGUF_TYPE_BF16 };

/* Relative RMS error ceiling per type on trial 1's weights (Gaussian with
 * outliers), about 1.5x what each type measures: it catches a layout
 * mismatch with the dequantizer, not a small quality change. */
static double max_rel_err(int type) {
    switch (type) {
    case GGUF_TYPE_Q2_K: return 0.35;
    case GGUF_TYPE_Q3_K: case GGUF_TYPE_Q4_0: case GGUF_TYPE_Q4_1: case GGUF_TYPE_Q4_K: return 0.17;
    case GGUF_TYPE_Q5_0: case GGUF_TYPE_Q5_1: case GGUF_TYPE_Q5_K: return 0.12;
    case GGUF_TYPE_Q6_K: return 0.06;
    case GGUF_TYPE_Q8_0: return 0.02;
    default: return 0.005;
    }
}

static void test_threads_and_round_trip(void) {
    const int nrow = 96, n = 768, experts = 3;
    float *x = malloc(sizeof(float) * nrow * n), *qw = malloc(sizeof(float) * n * experts);
    float *back = malloc(sizeof(float) * nrow * n);
    for (int e = 0; e < experts; e++) kqt_fill(0, x, nrow, n, qw + e * n);
    kqt_fill(1, x, nrow, n, qw);
    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "pool");
    for (size_t t = 0; t < sizeof(g_types) / sizeof(g_types[0]); t++) {
        int type = g_types[t];
        size_t rs = kq_row_size(type, n);
        unsigned char *a = malloc(rs * nrow), *b = malloc(rs * nrow);
        KqTensorArgs args = { type, x, a, nrow, n, nrow / experts, qw };
        size_t na = kq_quantize_tensor(&args, NULL);
        args.dst = b;
        size_t nb = kq_quantize_tensor(&args, tp);
        TEST_ASSERT(na == rs * nrow && nb == na && memcmp(a, b, na) == 0,
                    "pool and caller give the same bytes");
        /* Each expert used its own imatrix row: expert 1 alone matches. */
        unsigned char *c = malloc(rs * (nrow / experts));
        kq_quantize_rows(type, x + (size_t)(nrow / experts) * n, c, nrow / experts, n, qw + n);
        TEST_ASSERT(memcmp(c, a + rs * (nrow / experts), rs * (nrow / experts)) == 0,
                    "expert 1 is quantized with its own importance weights");
        free(c);
        TEST_ASSERT(gguf_dequant(back, a, type, (size_t)nrow * n) == 0, "davros dequantizes it");
        double se = 0, sx = 0;
        for (int i = 0; i < nrow * n; i++) {
            se += (double)(back[i] - x[i]) * (back[i] - x[i]);
            sx += (double)x[i] * x[i];
        }
        double rel = sqrt(se / sx);
        if (getenv("KQ_VERBOSE") || rel > max_rel_err(type)) printf("  %s: relative error %.4f\n", gguf_type_name((GGUFType)type), rel);
        TEST_ASSERT(rel <= max_rel_err(type), "round trip error within the type's bound");
        free(a);
        free(b);
    }
    threadpool_destroy(tp);
    free(x);
    free(qw);
    free(back);
}

static void test_bad_shapes(void) {
    float x[300] = { 0 };
    unsigned char q[1024];
    TEST_ASSERT(kq_row_size(GGUF_TYPE_Q4_K, 300) == 0, "Q4_K needs whole 256-blocks");
    TEST_ASSERT(kq_quantize_rows(GGUF_TYPE_Q4_K, x, q, 1, 300, NULL) == 0, "refused");
    TEST_ASSERT(kq_row_size(GGUF_TYPE_IQ2_XXS, 256) == 0, "a type it cannot write");
    TEST_ASSERT(kq_row_size(GGUF_TYPE_Q8_0, 32) == 34, "Q8_0 row size");
}

int main(void) {
    printf("=== quant/kquant ===\n");
    RUN_TEST(test_bit_identical_to_llama_cpp);
    RUN_TEST(test_threads_and_round_trip);
    RUN_TEST(test_bad_shapes);
    TEST_SUMMARY();
}
