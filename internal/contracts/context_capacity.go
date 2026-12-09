package contracts

// AuxiliaryRequestFits verifies Runtime's complete serialized auxiliary request
// using the common conservative byte/framing/output bound (PLN-R128). A zero
// total denotes an omitted separate token budget, not an omitted context limit.
// This is admission accounting, not an exact provider tokenizer.
func AuxiliaryRequestFits(inputBytes int64, messages, window, output, total int) bool {
	if inputBytes < 0 || messages < 1 || messages > 4096 {
		return false
	}
	if window <= 0 || output <= 0 || output >= window || total < 0 {
		return false
	}
	framing := int64(1024)
	if messages > 8 {
		framing += int64(128 * messages)
	}
	if inputBytes > int64(window)-int64(output)-framing {
		return false
	}
	required := inputBytes + framing + int64(output)
	return required <= int64(window) && (total == 0 || required <= int64(total))
}
